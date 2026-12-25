#!/usr/bin/env python3
"""naive kernel 和原 small_m kernel 的 ktrace 时间线并排对比。

  python3 analyze_naive_ktrace.py <naive 打点目录> [原 small_m 打点目录,逗号分隔]

读取和单 launch 的统计直接复用同目录的 analyze_small_m_ktrace.py（两个 kernel 用同一套标记名）。
原 small_m 的打点数据不在仓库里，默认读 /shared_nfs/cguo/megamoe/bench_logs/v41_flash_ep8_ktrace/run1,run2。
naive 的 p4_plan_nv 标记本工作组进入 GEMM2。g2_unit 开始到 g2_go 包含行表准备和等待对应 M tile 就绪。
"""
import glob
import importlib.util
import os
import statistics as st
import sys

spec = importlib.util.spec_from_file_location(
    "orig", os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyze_small_m_ktrace.py"))
orig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orig)

REF_DIRS = ("/shared_nfs/cguo/megamoe/bench_logs/v41_flash_ep8_ktrace/run1,"
            "/shared_nfs/cguo/megamoe/bench_logs/v41_flash_ep8_ktrace/run2")

MILESTONES = [
    ("entry_last", "全部 CTA 进入"),
    ("send_drained_med", "producer 发送落地（中位）"),
    ("send_drained_max", "producer 发送落地（最晚）"),
    ("producer_done_max", "最后一个 producer 发出 done 标志"),
    ("flags_med", "看到 8 个 rank 的 done 标志（中位）"),
    ("plan_med", "plan 建好 = dispatch 结束（中位）"),
    ("g1_first_start", "第一个 GEMM1 单元开始"),
    ("g1_done_med", "一半 CTA 做完 GEMM1"),
    ("g1_last_end", "最后一个 GEMM1 单元结束"),
    ("g2_first_go", "第一个 GEMM2 单元开始"),
    ("g2_done_med", "一半 CTA 做完 GEMM2"),
    ("g2_last_end", "最后一个 GEMM2 单元结束"),
    ("ticket_max", "最后一张 combine ticket（结果行全部写到源 rank）"),
    ("peer_flags_med", "reducer 看到 8 个 rank 的完成标志（中位）"),
    ("reduced_max", "求和写出完成"),
    ("end", "kernel 结束"),
]


def steady(dirs, producers=224, skip=1):
    runs = []
    for d in dirs.split(","):
        for p in sorted(glob.glob(d + "/ktrace_bs*_rank*.pkl")):
            _, launches = orig.load(p)
            runs += [orig.analyse_launch(w, producers) for w in launches[skip:]]
    return runs


def mean_of(runs, key, field="milestones"):
    return st.mean(x[field].get(key, 0.0) for x in runs)


def main():
    naive = steady(sys.argv[1])
    ref = steady(sys.argv[2] if len(sys.argv) > 2 else REF_DIRS)
    print(f"launch 数：naive {len(naive)}，原 small_m {len(ref)}（每个 rank 去掉第一个 launch，取平均）")
    print(f"GEMM 单元数：naive GEMM1 {mean_of(naive, 'g1_units'):.0f} / GEMM2 {mean_of(naive, 'g2_units'):.0f}，"
          f"原 small_m {mean_of(ref, 'g1_units'):.0f} / {mean_of(ref, 'g2_units'):.0f}；"
          f"reducer 数 naive {mean_of(naive, 'reducers'):.0f}，原 {mean_of(ref, 'reducers'):.0f}")
    print("\n| 事件 | 原 small_m (µs) | naive (µs) | 差 |")
    print("|---|---|---|---|")
    for key, label in MILESTONES:
        a, b = mean_of(ref, key), mean_of(naive, key)
        print(f"| {label} | {a:.1f} | {b:.1f} | {b - a:+.1f} |")

    def phases(runs):
        plan = mean_of(runs, "plan_med")
        ticket = mean_of(runs, "ticket_max")
        end = mean_of(runs, "end")
        return plan, ticket - plan, end - ticket, end

    print("\n| 阶段（墙钟） | 原 small_m (µs) | naive (µs) | 差 |")
    print("|---|---|---|---|")
    for name, a, b in zip(("dispatch（0 → plan 建好）", "GEMM（plan → 最后一张 ticket）", "combine（最后一张 ticket → 结束）", "合计"),
                          phases(ref), phases(naive)):
        print(f"| {name} | {a:.1f} | {b:.1f} | {b - a:+.1f} |")

    print("\n-- CTA 时间分配（每个 CTA 平均，µs）")
    keys = sorted({k for x in ref + naive for k in x["acc"]})
    print("| 状态 | 原 small_m | naive |")
    print("|---|---|---|")
    for k in keys:
        label = k
        if k.startswith("08"):
            label = "08 工作组切换到 GEMM2（p3 到 p4）"
        elif k.startswith("09"):
            label = "09 GEMM2 单元准备及等待对应 M tile 就绪"
        print(f"| {label} | {mean_of(ref, k, 'acc'):.1f} | {mean_of(naive, k, 'acc'):.1f} |")


if __name__ == "__main__":
    main()
