/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.nvidia.spark.rapids.jni;

import ai.rapids.cudf.ColumnVector;
import ai.rapids.cudf.ColumnView;
import ai.rapids.cudf.DType;
import ai.rapids.cudf.DeviceMemoryBuffer;
import ai.rapids.cudf.HostMemoryBuffer;
import ai.rapids.cudf.NativeDepsLoader;
import ai.rapids.cudf.Table;

/**
 * Shared JNI entry points for GPU-Native Lightweight Shuffle (internal Spark Exchange codec),
 * Generic Compiler-Level NVRTC Table Reduce / GroupBy, and DICTIONARY32 helpers.
 * (External columnar file scanning uses Parquet or Standard Vortex via {@link VortexNative}.)
 */
public final class LencNative {
  static {
    NativeDepsLoader.loadNativeDeps();
  }

  private LencNative() {}

  public static ColumnVector decodeDictionary(ColumnView dictCol) {
    return new ColumnVector(decodeDictionaryNative(dictCol.getNativeView()));
  }

  public static ColumnVector remapDictionaryToCanonical(ColumnView dictCol, String[] literals) {
    return new ColumnVector(remapDictionaryToCanonicalNative(dictCol.getNativeView(), literals));
  }

  public static final class JitReduceProgram implements AutoCloseable {
    private long handle;

    private JitReduceProgram(long handle) {
      this.handle = handle;
    }

    public Table runOnTable(
        Table table,
        String[][] dictLits,
        int[] groupKeySlots,
        int maxGroups,
        byte[] aggKinds) {
      return new Table(runJitReduceTableNative(
          handle, table.getNativeView(), dictLits, groupKeySlots, maxGroups, aggKinds));
    }

    public JitReduceTaskAccumulator openTaskAccumulator(
        String[][] dictLits,
        int[] groupKeySlots,
        int maxGroups,
        byte[] aggKinds) {
      long accH = openJitReduceTaskNative(handle, dictLits, groupKeySlots, maxGroups, aggKinds);
      return new JitReduceTaskAccumulator(accH);
    }

    public Table runHighCardGroupBy(
        Table groupKeys,
        Table valueCols,
        String[][] dictLits,
        byte[] aggKinds) {
      return new Table(runJitReduceHighCardNative(
          handle, groupKeys.getNativeView(), valueCols.getNativeView(), dictLits, aggKinds));
    }

    @Override
    public void close() {
      if (handle != 0L) {
        long h = handle;
        handle = 0L;
        destroyJitReduceNative(h);
      }
    }
  }

  public static final class JitReduceTaskAccumulator implements AutoCloseable {
    private long handle;

    private JitReduceTaskAccumulator(long handle) {
      this.handle = handle;
    }

    public void addBatch(Table table) {
      addBatchJitReduceTaskNative(handle, table.getNativeView());
    }

    public Table finish() {
      return new Table(finishJitReduceTaskNative(handle));
    }

    @Override
    public void close() {
      if (handle != 0L) {
        long h = handle;
        handle = 0L;
        destroyJitReduceTaskNative(h);
      }
    }
  }

  public static JitReduceProgram compileJitReduce(String cudaSource, String kernelName) {
    return new JitReduceProgram(compileJitReduceNative(cudaSource, kernelName));
  }

  private static final int MAX_DRIVER_JIT_REDUCE_PTX_CACHE = 2048;
  private static final java.util.concurrent.ConcurrentHashMap<String, byte[]> JIT_REDUCE_PTX_CACHE =
      new java.util.concurrent.ConcurrentHashMap<>();
  private static final java.util.Set<String> JIT_REDUCE_PTX_IN_FLIGHT =
      java.util.concurrent.ConcurrentHashMap.newKeySet();
  private static final java.util.concurrent.ExecutorService JIT_REDUCE_PREWARM_EXEC =
      new java.util.concurrent.ThreadPoolExecutor(
          2, 2, 60L, java.util.concurrent.TimeUnit.SECONDS,
          new java.util.concurrent.LinkedBlockingQueue<>(256),
          r -> {
            Thread t = new Thread(r, "lenc-jitreduce-ptx-prewarm");
            t.setDaemon(true);
            return t;
          },
          new java.util.concurrent.ThreadPoolExecutor.DiscardPolicy());

  public static byte[] getCachedJitReducePtx(String cudaSource, String kernelName) {
    return JIT_REDUCE_PTX_CACHE.get(kernelName + ":" + cudaSource);
  }

  public static void prewarmJitReducePtxAsync(String cudaSource, String kernelName) {
    String key = kernelName + ":" + cudaSource;
    if (JIT_REDUCE_PTX_CACHE.containsKey(key) ||
        JIT_REDUCE_PTX_CACHE.size() >= MAX_DRIVER_JIT_REDUCE_PTX_CACHE) {
      return;
    }
    if (!JIT_REDUCE_PTX_IN_FLIGHT.add(key)) {
      return;
    }
    JIT_REDUCE_PREWARM_EXEC.execute(() -> {
      try {
        if (!JIT_REDUCE_PTX_CACHE.containsKey(key) &&
            JIT_REDUCE_PTX_CACHE.size() < MAX_DRIVER_JIT_REDUCE_PTX_CACHE) {
          byte[] ptx = compileJitReduceToPtxCpuOnlyNative(cudaSource, kernelName, "compute_75");
          if (ptx != null && ptx.length > 0) {
            JIT_REDUCE_PTX_CACHE.putIfAbsent(key, ptx);
          }
        }
      } catch (Throwable ignored) {
      } finally {
        JIT_REDUCE_PTX_IN_FLIGHT.remove(key);
      }
    });
  }

  /** Pure-CPU Driver-side PTX compilation with in-memory cache (no GPU needed). Returns null if unavailable. */
  public static byte[] tryCompileJitReduceToPtxCpuOnly(String cudaSource, String kernelName) {
    String key = kernelName + ":" + cudaSource;
    byte[] cached = JIT_REDUCE_PTX_CACHE.get(key);
    if (cached != null) {
      return cached;
    }
    try {
      byte[] ptx = compileJitReduceToPtxCpuOnlyNative(cudaSource, kernelName, "compute_75");
      if (ptx != null && ptx.length > 0 &&
          JIT_REDUCE_PTX_CACHE.size() < MAX_DRIVER_JIT_REDUCE_PTX_CACHE) {
        JIT_REDUCE_PTX_CACHE.putIfAbsent(key, ptx);
      }
      return ptx;
    } catch (Throwable t) {
      return null;
    }
  }

  public static JitReduceProgram loadJitReduceFromPtx(byte[] ptxBytes, String kernelName) {
    return new JitReduceProgram(loadJitReduceFromPtxNative(ptxBytes, kernelName));
  }

  public static DeviceMemoryBuffer[] splitAndEncodeShuffleToDevice(Table table, int... splits) {
    DeviceMemoryBuffer[] ret = new DeviceMemoryBuffer[2];
    boolean ok = false;
    try {
      long[] v = splitAndEncodeShuffleNative(table.getNativeView(), splits);
      ret[0] = DeviceMemoryBuffer.fromRmm(v[0], v[1], v[2]);
      ret[1] = DeviceMemoryBuffer.fromRmm(v[3], v[4], v[5]);
      ok = true;
      return ret;
    } finally {
      if (!ok) {
        if (ret[0] != null) ret[0].close();
        if (ret[1] != null) ret[1].close();
      }
    }
  }

  public static Table assembleAndDecodeShuffleFromDevice(
      HostMemoryBuffer dataHost,
      DeviceMemoryBuffer dataDev,
      long[] hostOffsets,
      DType[] dtypes,
      byte[] dictAsDictionary32) {
    int[] typeIds = new int[dtypes.length];
    int[] scales = new int[dtypes.length];
    for (int i = 0; i < dtypes.length; i++) {
      typeIds[i] = dtypes[i].getTypeId().getNativeId();
      scales[i] = dtypes[i].getScale();
    }
    return new Table(assembleAndDecodeShuffleNative(
        dataHost.getAddress(), dataDev.getAddress(), dataDev.getLength(),
        hostOffsets, typeIds, scales, dictAsDictionary32));
  }

  /** Column-pruned GPU decode for LightweightCachedBatchSerializer (only H2D-copies selected cols!). */
  public static Table decodeCachedLshfProjected(
      byte[] lshfBytes, int[] selectedCols, DType[] selectedDTypes) {
    int[] typeIds = new int[selectedDTypes.length];
    int[] scales = new int[selectedDTypes.length];
    for (int i = 0; i < selectedDTypes.length; i++) {
      typeIds[i] = selectedDTypes[i].getTypeId().getNativeId();
      scales[i] = selectedDTypes[i].getScale();
    }
    return new Table(decodeCachedLshfProjectedNative(lshfBytes, selectedCols, typeIds, scales));
  }

  public static final class StarJoinBuildTable implements AutoCloseable {
    private long handle;

    private StarJoinBuildTable(long handle) {
      this.handle = handle;
    }

    public long getHandle() {
      return handle;
    }

    @Override
    public void close() {
      if (handle != 0L) {
        long h = handle;
        handle = 0L;
        destroyStarJoinTableNative(h);
      }
    }
  }

  public static StarJoinBuildTable buildStarJoinTable(ColumnView keyCol) {
    return new StarJoinBuildTable(buildStarJoinTableNative(keyCol.getNativeView()));
  }

  public static long runStarJoinCount(
      Table factTable, int[] probeOrds, StarJoinBuildTable[] buildTables, int[] extraNotNull) {
    long[] bHandles = new long[buildTables.length];
    for (int i = 0; i < buildTables.length; i++) {
      bHandles[i] = buildTables[i].getHandle();
    }
    return runStarJoinCountNative(factTable.getNativeView(), probeOrds, bHandles, extraNotNull);
  }

  public static Table runStarJoinMaterialize(
      Table factTable,
      int rowStart,
      int rowEnd,
      int[] probeOrds,
      StarJoinBuildTable[] buildTables,
      Table[] dimTables,
      int[] extraNotNull,
      int[] outSrcTable,
      int[] outSrcCol) {
    long[] bHandles = new long[buildTables.length];
    long[] dHandles = new long[dimTables.length];
    for (int i = 0; i < buildTables.length; i++) {
      bHandles[i] = buildTables[i].getHandle();
      dHandles[i] = (dimTables[i] != null) ? dimTables[i].getNativeView() : 0L;
    }
    return new Table(runStarJoinMaterializeNative(
        factTable.getNativeView(), rowStart, rowEnd, probeOrds, bHandles, dHandles, extraNotNull,
        outSrcTable, outSrcCol));
  }

  private static native long decodeDictionaryNative(long colView);

  private static native long remapDictionaryToCanonicalNative(long colView, String[] literals);

  private static native long[] splitAndEncodeShuffleNative(long tableView, int[] splits);

  private static native long[] assembleAndDecodeShuffleNative(
      long hostAddr, long dataDevAddr, long dataDevLen, long[] hostOffsets,
      int[] typeIds, int[] scales, byte[] dict32);

  private static native long[] decodeCachedLshfProjectedNative(
      byte[] lshfBytes, int[] selectedCols, int[] typeIds, int[] scales);

  private static native long compileJitReduceNative(String cudaSrc, String kernelName);
  private static native byte[] compileJitReduceToPtxCpuOnlyNative(
      String cudaSrc, String kernelName, String computeArch);
  private static native long loadJitReduceFromPtxNative(byte[] ptxBytes, String kernelName);

  private static native void destroyJitReduceNative(long progHandle);

  private static native long[] runJitReduceTableNative(
      long progHandle, long tableView, String[][] dictLits,
      int[] groupKeySlots, int maxGroups, byte[] aggKinds);

  private static native long openJitReduceTaskNative(
      long progHandle, String[][] dictLits, int[] groupKeySlots, int maxGroups, byte[] aggKinds);

  private static native void addBatchJitReduceTaskNative(long accHandle, long tableView);

  private static native long[] finishJitReduceTaskNative(long accHandle);

  private static native void destroyJitReduceTaskNative(long accHandle);

  private static native long[] runJitReduceHighCardNative(
      long progHandle, long gkView, long valView, String[][] dictLits, byte[] aggKinds);

  private static native long buildStarJoinTableNative(long keyColView);

  private static native void destroyStarJoinTableNative(long handle);

  private static native long runStarJoinCountNative(
      long factTableView, int[] probeOrds, long[] buildTableHandles, int[] extraNotNull);

  /**
   * Decodes and concatenates N GPU-resident LSHF DeviceMemoryBuffers (e.g. from UCX Shuffle)
   * directly into one cuDF Table with zero full-buffer D2H/H2D transfers.
   */
  public static Table decodeLshfDeviceBuffers(DeviceMemoryBuffer[] devBufs, DType[] colTypes) {
    long[] addrs = new long[devBufs.length];
    long[] lens = new long[devBufs.length];
    for (int i = 0; i < devBufs.length; i++) {
      addrs[i] = devBufs[i].getAddress();
      lens[i] = devBufs[i].getLength();
    }
    int[] tids = new int[colTypes.length];
    int[] scales = new int[colTypes.length];
    for (int i = 0; i < colTypes.length; i++) {
      tids[i] = colTypes[i].getTypeId().getNativeId();
      scales[i] = colTypes[i].getScale();
    }
    return new Table(decodeLshfDeviceBuffersNative(addrs, lens, tids, scales));
  }

  private static native long[] decodeLshfDeviceBuffersNative(
      long[] devAddrs, long[] devLens, int[] typeIds, int[] scales);

  private static native long[] runStarJoinMaterializeNative(
      long factTableView, int rowStart, int rowEnd, int[] probeOrds, long[] buildTableHandles,
      long[] dimTableViews, int[] extraNotNull, int[] outSrcTable, int[] outSrcCol);
}
