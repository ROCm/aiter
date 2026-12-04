# baseline 与 B8 独立三轮复测（2026-12-04）

本次按用户要求重新运行两版，各三次并取中值。**完整链 `per_layer_us`：baseline 1369.491469 µs/layer，B8 1374.890781 µs/layer，B8比baseline增加0.394257%。独立 `per_layer_megamoe_us`：baseline 1123.354922 µs/layer，B8 1129.309653 µs/layer，B8比baseline增加0.530085%。**

固定e08-1（`amd@10.223.206.118`）/`hyg_fyd1`、EP4/T8192 per rank/H7168/I2048/CLI routed E256/topk8/shared1、uniform non-balanced routing、random normal input、seed0。内部global E260/local E65/topk9。layers8、warmup5、iters20、acc_verify1；用户修改的benchmark保持不变。

单位为 µs/layer。

| 轮次 | baseline `per_layer_us` | B8 `per_layer_us` | baseline `per_layer_megamoe_us` | B8 `per_layer_megamoe_us` |
|---|---:|---:|---:|---:|
| 1 | 1369.491469 | 1368.503344 | 1121.936412 | 1124.509050 |
| 2 | 1372.506687 | 1374.890781 | 1130.109101 | 1129.309653 |
| 3 | 1368.348375 | 1380.565125 | 1123.354922 | 1131.574063 |
| **三次中值** | **1369.491469** | **1374.890781** | **1123.354922** | **1129.309653** |

| 指标 | B8 − baseline | B8相对baseline变化 |
|---|---:|---:|
| `per_layer_us` | +5.399312 µs/layer | 增加0.394257% |
| `per_layer_megamoe_us` | +5.954731 µs/layer | 增加0.530085% |

`per_layer_us` 每轮为完整八层chain的20次replay median，经四rank平均后除以8，包含RMSNorm/residual和replay/sync。`per_layer_megamoe_us` 使用layer0的固定输入/routing捕获单层MegaMoE graph，RMSNorm在graph外；每个样本连续replay该graph八次，再同步一次，取20组mean，经四rank平均后除以8。它包含MegaMoE内部kernel以及replay/sync开销。两项均分别对三次独立运行取median；它们使用各自的计时样本。

本组复测未达到0.25%保留门槛；该结论与此前0.301950864%的正式组结果分别保存，不混合样本。 计时期间源码保持原样；测试全部完成后，按用户最新指示撤销四个未提交的B8修改，生产恢复为本组baseline。

## 当前源码与提交范围

本次baseline的九个冻结文件（含用户benchmark）与恢复后的本地源码SHA256全部相同。四个prefetch文件的baseline内容也与原HEAD `21fba390de14ef0f91274aa5ed3251463f40e51d` 相同，因此恢复后没有新的源码diff。提交保存本次性能报告，源码保持baseline；原B8文件已备份至 `.codex_tmp/tdm_opt_e08_20261129/user_restore_baseline_20261204/tested_B8_source/`，恢复回执为同目录 `receipt.json`。恢复内容与刚完成三次复测的baseline逐字节一致。

运行顺序为baseline1/B8-1/B8-2/baseline2/baseline3/B8-3，全部同boot：`ba100e7b-e085-47fd-a647-2f9233dac509`。每次通过 `gpu_users.sh`、全卡无KFD/renderD进程、busy=0、VRAM≤50%的前后门禁；计时期间不并发查询GPU。六次准确性、四rankbitwise以及各次实际四个code object的ISA均通过，共24个实际对象。

baseline使用预取修改前冻结的c30，B8在计时期间直接使用当时生产默认路径，不设置额外调优env。每次使用独立cache。旧baseline loader最初因新旧模块混用在导入阶段失败，没有有效计时；该记录保留在 `inst_prefetch_retest_import_failure01.json`，不纳入六次样本。修正只在隔离测试入口：先安装冻结module finder，避免parent package提前导入生产protocol；共享driver和生产代码没有被覆盖。

原始结果：`.codex_tmp/tdm_opt_e08_20261129/inst_prefetch_results_ipfbaseb8repeat02.json`；统计：`summary_inst_prefetch_ipfbaseb8repeat02.json`；运行日志：`inst_prefetch_base_b8_repeat02.log`。每个case保存 `record.json`、`bench.log`、完整容器 `command.sh`，实际ISA审计位于 `actual_retest_ipfbaseb8repeat02_00–05/`。

- ipfbase，第1次：`ipfbaseb8repeat02_00_a1_ipfbaseb8repeat02_ipfbase_r1_r1`。
- ipfb8，第1次：`ipfbaseb8repeat02_01_a1_ipfbaseb8repeat02_ipfb8_r1_r1`。
- ipfb8，第2次：`ipfbaseb8repeat02_02_a1_ipfbaseb8repeat02_ipfb8_r2_r1`。
- ipfbase，第2次：`ipfbaseb8repeat02_03_a1_ipfbaseb8repeat02_ipfbase_r2_r1`。
- ipfbase，第3次：`ipfbaseb8repeat02_04_a1_ipfbaseb8repeat02_ipfbase_r3_r1`。
- ipfb8，第3次：`ipfbaseb8repeat02_05_a1_ipfbaseb8repeat02_ipfb8_r3_r1`。

可复用工具：`run_inst_prefetch_two_version_retest.py`、`case_runner_inst_prefetch_atomic.py`、`benchmark_prefetch_retest_entry.py` 和 `render_inst_prefetch_two_version_retest.py`。本次数据与[此前四策略正式验收](megamoe_inst_prefetch_impl_pr7827_20261204.md)分别保存。

用户随后要求先跑完测试，再commit/push并pull到e08-1；Git操作在六次测试完成后执行，发布记录单独保存。
