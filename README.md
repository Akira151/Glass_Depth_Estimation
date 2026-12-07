本工具用于构建带有玻璃表面深度的 RGB-D 数据集。输入为已配对、对齐的 RGB 图像、原始深度图和玻璃分割 mask；程序利用玻璃周围的窗框深度估计玻璃平面，输出补全后的完整深度图和各玻璃平面的独立深度图。

处理顺序：提取玻璃 mask → 生成 `mask.txt` → 配置并运行深度预处理 → 生成 `depth_fitted_fused.txt` → 用于 SLAM。

## 1. 准备输入

### 提取玻璃 mask

下载本项目的数据集后，每个序列包含 `rgb/` 和 `depth/` 两个目录。本文使用 CGSDNet-Depth 进行玻璃分割。请参照 [CGSDNet-Depth](https://github.com/CZYQiYueShang/DRL-GSS/tree/main/CGSDNet-Depth) 的说明提取 mask，并将结果保存到各序列的 `mask/` 目录。

原始深度图须为单通道 16 位图像，单位为毫米；mask 须为与深度图同尺寸的单通道 8 位图像，建议用 `255` 表示玻璃、`0` 表示背景。

### 生成 mask.txt（深度预处理前）

**`mask.txt` 是深度预处理的必需输入。** 提取 mask 后，将 [generate_mask_txt.sh](generate_mask_txt.sh) 复制到序列目录，与 `mask/` 同级，并在该目录执行：

```sh
sh generate_mask_txt.sh
```

mask 文件名应为 `<时间戳>.png`。脚本按时间戳数值排序，生成或覆盖 `mask.txt`，无需传入参数。

准备完成后，每个序列的目录结构如下：

```text
/data/glass_dataset/            # 数据集根目录
└── seq01/                      # 一个序列
    ├── associations.txt
    ├── mask.txt
    ├── rgb/
    │   ├── 1700000000.000000.png
    │   └── 1700000000.033333.png
    ├── depth/
    │   ├── 1700000000.000000.png
    │   └── 1700000000.033333.png
    └── mask/
        ├── 1700000000.000000.png
        └── 1700000000.033333.png
```

### 确认输入清单

`associations.txt` 每行四列，依次为 RGB 时间戳、RGB 路径、深度时间戳、深度路径。所有路径均相对于序列目录：

```text
1700000000.000000 rgb/1700000000.000000.png 1700000000.000000 depth/1700000000.000000.png
1700000000.033333 rgb/1700000000.033333.png 1700000000.033333 depth/1700000000.033333.png
```

`mask.txt` 每行两列，依次为时间戳和 mask 路径：

```text
1700000000.000000 mask/1700000000.000000.png
1700000000.033333 mask/1700000000.033333.png
```

**两份清单必须逐行对应，帧数一致。** 程序按行读取图像，不会重新匹配时间戳。请确认 mask 无缺帧或多余帧，且 `associations.txt` 按相同的时间戳顺序排列。

## 2. 配置路径、内参和保存开关

打开 [src/depth_glass_fit_saver.cpp](src/depth_glass_fit_saver.cpp)，在 `main()` 中设置数据集根目录和待处理序列：

```cpp
const std::string dataset_root_path = "/data/glass_dataset/";
const std::vector<std::string> datasets = {"seq01", "seq02"};
```

`datasets` 中只填写序列目录名。上述配置会依次处理 `/data/glass_dataset/seq01/` 和 `/data/glass_dataset/seq02/`。

在同一文件开头，将 `kEnableWrite` 和 `kCamera` 的定义替换为：

```cpp
constexpr bool kEnableWrite = true;  // 保存预处理结果
const CameraIntrinsics kCamera{390.38f, 390.38f, 324.15f, 243.98f}; // fx, fy, cx, cy
```

示例内参为当前默认值，请替换为实际相机的标定结果，顺序为 `fx, fy, cx, cy`。

**正式构建时须将 `kEnableWrite` 设为 `true`。** 源码默认值为 `false`，不保存玻璃深度结果；开启后，结果写入 `dataset_root_path/<序列名>/` 下的相应目录。

路径、内参和保存开关修改后均需重新编译。拟合参数的调整方法见第 6 节。

## 3. 编译并运行预处理

依赖 CMake 3.16 及以上版本、支持 C++17 的编译器，以及 OpenCV 的 `core`、`imgproc`、`imgcodecs`、`highgui` 模块；OpenMP 为可选依赖。

完成输入准备和配置后，在本工程目录执行：

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
./build/depth_glass_fit_saver
```

程序通过 OpenCV 窗口显示结果，在窗口内可使用以下按键：


| 按键        | 操作                              |
| ----------- | --------------------------------- |
| `k`         | 暂停或继续播放                    |
| `n` / `p`   | 切换到下一帧 / 上一帧，并暂停播放 |
| `q` / `Esc` | 退出；尚未处理的帧不会生成结果    |

正式构建时，确认启动日志显示 `[WRITE] enabled`，并让程序从第一帧运行到所有序列结束。开启保存后，回看已处理帧会重新处理，同名输出会被覆盖。

检查指定帧或从中途继续处理时，可指定起始 RGB 时间戳：

```sh
./build/depth_glass_fit_saver --start-timestamp 1700000000.033333
# 等价的短选项
./build/depth_glass_fit_saver -s 1700000000.033333
```

程序从第一条 RGB 时间戳大于或等于指定值的记录开始处理，该条件分别应用于每个序列。此选项只设置起点，不会自动检查缺失帧或跳过已保存帧；完整构建时无需添加。

## 4. 查看预处理结果

开启保存后，结果写入各自的序列目录，并以 RGB 文件名命名。以 `1700000000.000000.png` 为例：

```text
seq01/
├── rgb/                              # 原始 RGB
├── depth/                            # 原始深度
├── mask/                             # 输入玻璃 mask
├── associations.txt
├── mask.txt
├── depth_fitted_fused.txt             # 完成第 5 节后生成
├── depth_fitted_fused/
│   └── 1700000000.000000.png          # 融合后的完整深度图
├── depth_fitted/
│   └── 1700000000.000000/
│       ├── 0.png                     # 第一个成功拟合平面的玻璃深度
│       └── 1.png                     # 第二个成功拟合平面的玻璃深度（如有）
├── depth_fitted_vis/
│   └── 1700000000.000000.png
├── depth_fitted_fused_vis/
│   └── 1700000000.000000.png
└── depth_vis/                        # 自动生成的原始深度预览
```


| 输出                                 | 内容与用途                                                                                                                                 |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `depth_fitted_fused/<RGB文件名>`     | 补全后的完整深度图。有效的玻璃平面深度替换对应区域，其余区域保留原始深度，供 SLAM、训练或评测使用。                                        |
| `depth_fitted/<RGB帧名>/<编号>.png`  | 每个成功拟合且有非零深度的平面组单独保存一张深度图，组内玻璃区域以外均为`0`，用于读取独立平面深度。`<RGB帧名>` 为去掉扩展名的 RGB 文件名。 |
| `depth_fitted_vis/<RGB文件名>`       | 各平面深度的伪彩色横向拼接图，用于检查拟合结果；无成功平面时为`1×1` 占位图。                                                              |
| `depth_fitted_fused_vis/<RGB文件名>` | 融合深度的伪彩色图，用于检查整体补全效果。                                                                                                 |
| `depth_vis/<原始深度文件名>`         | 自动生成的原始深度伪彩色图，用于对照补全前后的结果。                                                                                       |

融合深度和各平面的独立深度均为与原始深度同尺寸的单通道 16 位图像，单位为毫米。没有成功拟合平面的帧仍会保存融合深度，内容与原始深度相同，对应的 `depth_fitted/<RGB帧名>/` 目录可以为空。

## 5. 生成融合深度清单（深度预处理后）

确认各帧的融合深度已保存到 `depth_fitted_fused/` 后，将 [generate_depth_fitted_fused_txt.sh](generate_depth_fitted_fused_txt.sh) 复制到序列目录，并在该目录执行：

```sh
sh generate_depth_fitted_fused_txt.sh
```

脚本根据 `depth_fitted_fused/` 中现有的 PNG 文件，按时间戳数值排序并生成或覆盖 `depth_fitted_fused.txt`，无需传入参数。当前脚本同时更新 `mask.txt`；不存在的目录会跳过。

清单中每行依次为时间戳和融合深度路径：

```text
1700000000.000000 depth_fitted_fused/1700000000.000000.png
1700000000.033333 depth_fitted_fused/1700000000.033333.png
```

**构建完成后，应确保每个输入帧都有对应的融合深度图。** 用于 `ORB_SLAM3_detailed_comments` 前，检查 `associations.txt`、`mask.txt` 和 `depth_fitted_fused.txt` 帧数一致、逐行对应，且所列图像均存在。该 SLAM 入口不跳过注释行，清单中不要添加 `#` 表头。

`associations.txt` 中的深度路径继续指向原始 `depth/`。SLAM 直接读取 `depth_fitted/<RGB帧名>/` 中的各平面深度，无需生成 `depth_fitted.txt`。

## 6. 调整拟合参数

### 优先关注的四项参数

先使用默认参数检查几帧结果，再根据出现的问题调整对应参数：


| 控制内容           | 参数与默认值                                        | 调整建议                                                                                                                                   |
| ------------------ | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| **窗框取样范围**   | `frame_expand_radius_px = 30`（像素）               | 范围太窄、取不到窗框时增大；混入周围墙面或背景时减小。须大于`0`。                                                                          |
| **拟合距离容差**   | `ransac_distance_threshold_m = 0.1`（米，即 10 cm） | 点到平面的允许距离。错误深度被保留时减小；真实窗框因深度噪声被排除时适当增大。须大于`0`。                                                  |
| **拟合保留点比例** | `min_observation_inlier_ratio = 0.3`                | 保留点数须占候选窗框像素数的至少**30%**，分母包含无深度像素。出现 `keep/mask ratio` 拒绝提示且窗框深度确实稀疏时可降低；提高则筛选更严格。 |
| **玻璃组面积比例** | `min_group_glass_ratio = 0.25`                      | 每组玻璃面积须占本帧全部检测玻璃面积的至少**25%**。小平面因 `glass ratio` 被拒绝时可降低；提高会舍弃更多小平面。                           |

两个比例的分母不同：`min_observation_inlier_ratio` 对应候选窗框区域，`min_group_glass_ratio` 对应本帧全部检测到的玻璃区域。

### 修改方法

在 [src/depth_glass_fit_saver.cpp](src/depth_glass_fit_saver.cpp) 开头，将 `const EstimatorOptions kEstimatorOptions;` 替换为以下配置，再修改对应数值：

```cpp
const EstimatorOptions kEstimatorOptions = [] {
    EstimatorOptions options;
    options.frame_expand_radius_px = 30;
    options.ransac_distance_threshold_m = 0.1f;
    options.min_observation_inlier_ratio = 0.3f;
    options.min_group_glass_ratio = 0.25f;
    return options;
}();
```

示例使用当前默认值，未列出的参数也保持默认。修改后重新编译并运行预处理。

<details>
<summary>其他参数（通常保持默认，遇到对应问题时再调整）</summary>

完整默认值见 [include/glass_depth_estimator.hpp](include/glass_depth_estimator.hpp) 中的 `EstimatorOptions`；按需在上面的配置中添加 `options.字段名 = 数值;`。


| 参数                              | 默认值   | 用途与调整方向                                                               |
| --------------------------------- | -------- | ---------------------------------------------------------------------------- |
| `min_plane_normal_dot`            | `0.99`   | 平面朝向相似度下限。不同朝向的平面被误合并时提高；同一平面被拆分时可降低。   |
| `max_plane_depth_difference_m`    | `0.15` m | 两平面在两个玻璃块中心处预测深度的允许差。前后不同平面误合并时减小。         |
| `support_band_px`                 | `8` px   | 窗框支持点距玻璃包围框边的最大距离。mask 边界与窗框有偏移时可增大。          |
| `min_support_pixels`              | `30`     | 一条边所需的最少有效支持点。降低可接受更稀疏的深度。                         |
| `min_support_span_ratio`          | `0.25`   | 支持点沿一条边的跨度，至少占该边长度的 25%。提高可排除跨度过短的支撑。       |
| `image_border_margin_px`          | `2` px   | 判定玻璃贴近图像边缘的距离；贴边方向不计为有效支撑，增大会排除更多边缘情况。 |
| `min_observation_supported_sides` | `1`      | 单块玻璃进入拟合前所需的最少支撑方向数。提高会拒绝更多玻璃块。               |
| `long_frame_min_span_ratio`       | `0.75`   | 缺少四向支撑时，长窗框跨度占图像宽度或高度的最低比例。降低可放宽跨度要求。   |
| `glass_mask_threshold`            | `150`    | 玻璃 mask 二值化阈值。使用`0/255` mask 时保持默认即可。                      |
| `ransac_iterations`               | `80`     | 拟合尝试次数。离群点多时可增加，耗时也会增加；必须大于`0`。                  |
| `parallel_ransac`                 | `true`   | 是否启用 RANSAC 并行采样，需在编译时支持 OpenMP。                            |

若日志出现 `missing frame side directions`，请检查窗框支撑。合并组须满足以下条件之一：四向均有支撑；上、下均有支撑且横向跨度达标；左、右均有支撑且纵向跨度达标。降低 `min_observation_supported_sides` 只会放宽单块玻璃的要求，合并组仍需满足上述条件。

</details>
