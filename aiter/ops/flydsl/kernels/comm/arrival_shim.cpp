// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// The MORI device calls that the arrival put / setup kernels (arrival_put.py) need and
// MORI's public FlyDSL binding (mori.cco.device.flydsl) does not export, compiled to
// bitcode against the installed MORI headers. The RDMA put uses the public binding.
//
// * ring_sdma_put_rsig: an SDMA put whose trailing atomic bumps the *receiver's*
//   signalBuf[sender * nQueues + queue]. The exported Sdma.put signals only the sender
//   (remoteSignal = false).
// * ring_sdma_signal_slot / ring_gda_signal_slot: the addresses of the SDMA and RDMA
//   signal slots, which the ARRIVAL_WAIT MHA v4 kernels and lse_merge poll.

#include "mori/cco/cco_scale_out.hpp"

using namespace mori::cco;

#define RING_DEV extern "C" __device__ __attribute__((always_inline, visibility("default")))

RING_DEV int ring_sdma_put_rsig(uint64_t dc, int peer, uint64_t dst, uint64_t src, uint64_t bytes,
                                int qid) {
  const ccoDevComm& c = *reinterpret_cast<const ccoDevComm*>(dc);
  ccoSdmaDispatchChunked<ccoCoopThread, false, true, ccoSdmaOptFlagsDefault,
                         ccoSdmaThreadIndependent>(
      c.sdma, peer, c.sdma.sdmaNumQueue, reinterpret_cast<void*>(dst),
      reinterpret_cast<void*>(src), static_cast<size_t>(bytes), qid,
      static_cast<uint32_t>(c.lsaRank), static_cast<uint32_t>(c.lsaSize));
  return 0;
}

RING_DEV uint64_t ring_sdma_signal_slot(uint64_t dc, int sender, int qid) {
  const ccoDevComm& c = *reinterpret_cast<const ccoDevComm*>(dc);
  return reinterpret_cast<uint64_t>(c.sdma.signalBuf + sender * c.sdma.sdmaNumQueue + qid);
}

RING_DEV uint64_t ring_gda_signal_slot(uint64_t dc, int sid) {
  const ccoDevComm& c = *reinterpret_cast<const ccoDevComm*>(dc);
  return reinterpret_cast<uint64_t>(c.ibgda.signalBuf + sid);
}
