# Clamp 线性化更新：R7

本更新基于 `unaligned-linearization-clamp` 的提交
`440e3d9aa0bf808ef5175f7ee64cc08912b9c744`，保留已有的非对齐分段、
clamp 和复合索引处理。它是正在验证的修复候选；截至 2026-11-28，
尚未完成 A2/A3/A5 完整模型的端到端性能验收。

## 修改内容

- 对可证明非负、相关运算不溢出的索引，将块内不变的 div/rem 提升为标量。
  正静态除数、起点与步长的关系由代码证明，不把 `multiple_of` 提示当作证明。
- 对块内完整周期保留局部坐标；对于负数、可能溢出、跨越未证明的周期边界等情况，
  保留原表达式。
- 分别试做原始坐标和规范化坐标的完整访存转换。在规范化丢失 clamp 转换，或增加
  仍依赖 tensor div/rem 的间接读写时，选择原有转换结果。读和写独立比较。
- 保留已完成的分段/复合访问及其保护分支，避免重复执行 pass 时继续改写它们的
  坐标；保留已证明对齐、共享指针与 mask 坐标的原有路径。
- 修正 `PtrAnalysis` 对商/余数规范化的非负证明条件。

这些选择发生在编译期，没有为该选择加入运行时分支。结构计数只用于保守地避免
丢失已有转换，并不是完整的时延或搬运量模型。由于可能试做两次转换，不能据此
声称编译时间不增加，编译时间需要单独采集。

## 开关与使用

按仓库原有说明构建本分支后，实验的两种口径是：

```python
# 实验中的 Off；它并不关闭整个 structured pass。
options = {"optimize_dynamic_offset": False}

# 本分支的 clamp On。
options = {
    "optimize_dynamic_offset": True,
    "enable_composite_index_linearization": True,
}
```

请在独立环境中构建，使用独立编译缓存，并确认实际导入的 `libtriton.so` 来自
新构建。A5 的 SIMD/SIMT 混合后端选项仍由实验配置控制，本更新不更改这些选项。

## 已完成验证与限制

| 验证 | 已观察结果 | 范围 |
|---|---|---|
| 整数索引回归 | 三机各 16 例，150,656 个整数结果比较通过 | 实际 native pass 输出，独立 APInt 语义解释；非设备测速 |
| 内存语义回归 | 三机各 552 例通过 | 数值、有效读取地址集合、`other`、重复 pass、Off 不变性及转换覆盖回归 |
| 对齐路径 | 三机各 288 例规范化 On IR 与修复前 clamp 一致 | 有限回归集合，非所有可能输入的证明 |
| 选定模型 kernel 的完整后端编译 | A2 3 个、A3 4 个、A5 5 个通过 | 选定 kernel，不代表完整模型全部可编译 |
| A5 设备数值 | Llama/Phi-3 的 RoPE kernel 输出逐字节一致，边界保护通过 | B=4、S=1025，空闲卡 1 的短诊断 |

552 例“通过”表示没有引入语义或覆盖回归，**不表示每例都完全结构化**；安全回退
仍单独保留。A5 两轮相对修复前 clamp 的 kernel 加速比：Llama 为
1.0012×、0.9986×；Phi-3 为 0.9925×、0.9999×。这是不足 1% 的时延变化，
不是相对旧版 Off 的完整模型加速结论。

A2 的部分非对齐 causal mask 曾在 CANN 9.1 中出现 `memref.expand_shape` 布局类型
不匹配；这项完整模型阻碍仍在单独诊断中。本更新不能声明已经解决该问题。
A2/A3 修复版设备性能、三机完整模型收益，以及 A5 全模型不退化仍待验证。

## 运行新增索引回归

在已构建本分支、具备 NumPy 的环境中运行；输出目录必须尚不存在：

```bash
python third_party/ascend/unittest/test_block_index_normalization.py \
  --python-root "$PWD/python" \
  --out "$PWD/block-index-regression-output"
```

该脚本直接运行 native structured pass，并以独立解释器检查原始与转换后的
整数运算、溢出边界及重复 pass；不初始化 NPU。已有的 segmented、composite 和
hierarchical clamp 回归脚本保留在 `third_party/ascend/unittest` 中。
