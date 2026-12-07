This project provides dataset preprocessing for [GlassPlane-SLAM](https://github.com/Akira151/GlassPlane-SLAM). It takes RGB-D datasets containing only RGB images and raw depth images and generates augmented RGB-D datasets with glass segmentation masks and estimated glass surface depths for use in SLAM. Glass surface depths are estimated using depth measurements from surrounding window frames.

Processing pipeline:

Glass mask extraction → Generate `mask.txt` → Configure and run depth preprocessing → Generate `depth_fitted_fused.txt` → SLAM

## 1. Input Preparation

### Glass Mask Extraction

After downloading the dataset provided by this project, each sequence contains two directories: `rgb/` and `depth/`.

We use CGSDNet-Depth for glass segmentation. Please follow the instructions in [CGSDNet-Depth](https://github.com/CZYQiYueShang/DRL-GSS/tree/main/CGSDNet-Depth) to extract glass masks and save the results in the `mask/` directory of each sequence.

The raw depth images must be single-channel 16-bit images in millimeters. The masks must be single-channel 8-bit images with the same dimensions as the depth images. It is recommended to use `255` for glass regions and `0` for background regions.

### Generate mask.txt (Before Depth Preprocessing)

**`mask.txt` is a required input for depth preprocessing.**

After extracting the glass masks, copy [generate_mask_txt.sh](generate_mask_txt.sh) into the sequence directory, at the same level as `mask/`, and execute:

```sh
sh generate_mask_txt.sh
```

Mask filenames must follow the format `<timestamp>.png`. The script sorts the files numerically by timestamp and generates or overwrites `mask.txt`. No arguments are required.

After preparation, each sequence should have the following directory structure:

```text
/data/glass_dataset/            # Dataset root directory
└── seq01/                      # Individual sequence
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

### Generate associations.txt

Use the `associate.py` script provided by the [TUM RGB-D Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/tools) to associate RGB and depth images based on their timestamps.

Download the script and run the following command in each sequence directory:

```sh
python associate.py rgb.txt depth.txt > associations.txt
```

## 2. Configure Dataset Paths, Camera Intrinsics, and Output Settings

Open [src/depth_glass_fit_saver.cpp](src/depth_glass_fit_saver.cpp) and configure the dataset root directory and target sequences in `main()`:

```cpp
const std::string dataset_root_path = "/data/glass_dataset/";
const std::vector<std::string> datasets = {"seq01", "seq02"};
```

Only sequence directory names should be specified in `datasets`.

With the configuration above, the program processes the following sequences in order:

- `/data/glass_dataset/seq01/`
- `/data/glass_dataset/seq02/`

At the beginning of the same source file, replace the definitions of `kEnableWrite` and `kCamera` with:

```cpp
constexpr bool kEnableWrite = true;  // Save preprocessing results
const CameraIntrinsics kCamera{390.38f, 390.38f, 324.15f, 243.98f}; // fx, fy, cx, cy
```

The camera intrinsics shown above are the current default values. Replace them with the actual camera calibration parameters in the order `fx, fy, cx, cy`.

**For dataset generation, `kEnableWrite` must be set to `true`.**

The default value in the source code is `false`, meaning that the estimated glass depth results are not saved. Once enabled, the results are written to the corresponding directories under `dataset_root_path/<sequence_name>/`.

The program must be recompiled after modifying dataset paths, camera intrinsics, or output settings.

For details on adjusting plane fitting parameters, see Section 6.

## 3. Build and Run Glass Surface Depth Estimation

### Dependencies

- CMake 3.16 or later
- A compiler supporting C++17
- OpenCV with the following modules:
  - `core`
  - `imgproc`
  - `imgcodecs`
  - `highgui`
- OpenMP (optional for faster processing)

```sh
sudo apt update
sudo apt install -y build-essential cmake libopencv-dev
```

After preparing the input data and completing the configuration, execute the following commands from the project root directory:

```sh
bash build.sh
```

The program visualizes the processing results in OpenCV windows. The following keyboard controls are available:


| Key         | Action                                                         |
| ----------- | -------------------------------------------------------------- |
| `k`         | Pause or resume playback.                                      |
| `n` / `p`   | Move to the next or previous frame and pause playback.         |
| `q` / `Esc` | Exit the program. Unprocessed frames will not generate output. |

For full dataset generation, verify that the startup log displays `[WRITE] enabled` and allow the program to process all frames in all configured sequences.

When writing is enabled, revisiting a previously processed frame causes it to be processed again, overwriting any existing output files with the same names.

### Start Processing from a Specific Timestamp

To inspect a particular frame or resume processing from an intermediate point, specify a starting RGB timestamp:

```sh
./build/depth_glass_fit_saver --start-timestamp 1700000000.033333

# Equivalent short option
./build/depth_glass_fit_saver -s 1700000000.033333
```

## 4. Preprocessing Results

When output writing is enabled, the results are saved in the corresponding sequence directories using the RGB image filenames.

Taking `1700000000.000000.png` as an example, the output directory structure is as follows:

```text
seq01/
├── rgb/                              # Original RGB images
├── depth/                            # Original depth images
├── mask/                             # Input glass masks
├── associations.txt
├── mask.txt
├── depth_fitted_fused.txt             # Generated after Section 5
├── depth_fitted_fused/
│   └── 1700000000.000000.png          # Fused complete depth image
├── depth_fitted/
│   └── 1700000000.000000/
│       ├── 0.png                     # Depth of the first successfully fitted glass plane
│       └── 1.png                     # Depth of the second successfully fitted glass plane (if available)
├── depth_fitted_vis/
│   └── 1700000000.000000.png
├── depth_fitted_fused_vis/
│   └── 1700000000.000000.png
└── depth_vis/                        # Automatically generated raw depth visualizations
```

## 5. Generate the Fused Depth Association File (After Depth Preprocessing)

After confirming that the fused depth images have been saved in `depth_fitted_fused/`, copy [generate_depth_fitted_fused_txt.sh](generate_depth_fitted_fused_txt.sh) into the sequence directory and execute:

```sh
sh generate_depth_fitted_fused_txt.sh
```

The script scans the existing PNG files in `depth_fitted_fused/`, sorts them numerically by timestamp, and generates or overwrites `depth_fitted_fused.txt`.

Each line of the generated association file contains a timestamp and the corresponding fused depth image path:

```text
1700000000.000000 depth_fitted_fused/1700000000.000000.png
1700000000.033333 depth_fitted_fused/1700000000.033333.png
```

Finally, the preprocess for `GlassPlane_SLAM`is finished.

## 6. Optional: Adjust Plane Fitting Parameters

### Four Key Parameters

It is recommended to first inspect the results of several frames using the default parameters, and then adjust the relevant parameters according to the observed issues.


| Parameter Purpose                    | Parameter and Default Value                                       | Adjustment Guidelines                                                                                                                                                                                                                                                                                                                    |
| ------------------------------------ | ----------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Window frame sampling range**      | `frame_expand_radius_px = 30` (pixels)                            | Increase if the sampling region is too narrow to capture the window frame. Decrease if surrounding walls or background regions are included. Must be greater than`0`.                                                                                                                                                                    |
| **Plane fitting distance tolerance** | `ransac_distance_threshold_m = 0.1` (meters, equivalent to 10 cm) | Maximum allowable point-to-plane distance. Decrease if incorrect depth measurements are retained. Increase moderately if valid window frame measurements are rejected due to depth noise. Must be greater than`0`.                                                                                                                       |
| **Minimum observation inlier ratio** | `min_observation_inlier_ratio = 0.3`                              | Retained inliers must account for at least**30%** of the candidate window frame pixels. The denominator includes pixels without valid depth measurements. If observations are rejected due to `keep/mask ratio` and valid window frame depths are genuinely sparse, this value can be reduced. Increasing it imposes stricter filtering. |
| **Minimum glass group area ratio**   | `min_group_glass_ratio = 0.25`                                    | Each glass group must account for at least**25%** of the total detected glass area in the current frame. Reduce this value if small glass planes are rejected due to `glass ratio`. Increasing it removes more small planes.                                                                                                             |

<summary>Additional Parameters (Normally Keep the Default Values)</summary>


| Parameter                         | Default Value | Description and Adjustment Guidelines                                                                                                                                                                                             |
| --------------------------------- | ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `min_plane_normal_dot`            | `0.99`        | Minimum similarity between plane normal vectors. Increase if planes with different orientations are incorrectly merged. Decrease if a single plane is incorrectly split into multiple planes.                                     |
| `max_plane_depth_difference_m`    | `0.15` m      | Maximum allowable difference between the depths predicted by two planes at the centers of the two glass regions. Decrease if distinct planes at different depths are incorrectly merged.                                          |
| `support_band_px`                 | `8` px        | Maximum distance between window frame support points and the edges of the glass bounding box. Increase if there is a spatial offset between the mask boundary and the window frame.                                               |
| `min_support_pixels`              | `30`          | Minimum number of valid support points required for one side. Decrease to accept sparser depth measurements.                                                                                                                      |
| `min_support_span_ratio`          | `0.25`        | Minimum span of support points along one side, expressed as a fraction of the side length. The default requires at least 25% coverage. Increase to reject support regions with insufficient spatial coverage.                     |
| `image_border_margin_px`          | `2` px        | Distance threshold for determining whether a glass region is close to the image boundary. Sides touching the image boundary are not considered valid support directions. Increasing this value excludes more near-boundary cases. |
| `min_observation_supported_sides` | `1`           | Minimum number of supported sides required for an individual glass region before plane fitting. Increasing this value rejects more glass regions.                                                                                 |
| `long_frame_min_span_ratio`       | `0.75`        | Minimum span of a long window frame relative to the image width or height when support from all four directions is unavailable. Decrease to relax the span requirement.                                                           |
| `glass_mask_threshold`            | `150`         | Threshold for binarizing the glass mask. Keep the default value when using binary`0/255` masks.                                                                                                                                   |
| `ransac_iterations`               | `80`          | Number of RANSAC iterations. Increase when many outliers are present, at the cost of additional computation time. Must be greater than`0`.                                                                                        |
| `parallel_ransac`                 | `true`        | Enables parallel RANSAC sampling. Requires OpenMP support at compile time.                                                                                                                                                        |
