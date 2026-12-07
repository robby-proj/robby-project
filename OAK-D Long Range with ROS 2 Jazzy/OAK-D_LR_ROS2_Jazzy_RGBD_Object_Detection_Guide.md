# OAK-D Long Range with ROS 2 Jazzy

## RGB, object detection, and depth-based distance measurement

This guide describes an application-agnostic architecture for using a Luxonis
OAK-D Long Range camera as a synchronized RGB-D sensor under ROS 2 Jazzy. It
focuses on acquiring RGB and depth concurrently, running object-detection AI
models, and measuring the distance to each detected object.

The guide is not tied to a specific robot, user interface, inference runtime,
or object-detection model. The host computer can be x86-64 or ARM64 as long as
the required ROS 2 and DepthAI packages are available.

## 1. Camera characteristics that affect the design

The OAK-D Long Range is an RVC2-based USB camera with three AR0234 global-shutter
color sensors and an integrated BNO086 IMU. It is a passive-stereo device: it
does not include an IR illuminator or dot projector. The camera supports a
shorter 50 mm stereo baseline and a longer 150 mm baseline. The long baseline
is intended for accurate depth at larger distances. Luxonis reports typical
absolute depth error below 1.5% at distances below 7.5 m and below 2.5% from
7.5 m to 12.5 m.

The AR0234 sensor supports 1920 x 1200, but RVC2 stereo matching is limited to
1280 pixels in width. A normal full-field stereo configuration therefore scales
the stereo images to approximately 1280 x 800. Cropping instead of scaling can
preserve more angular resolution at the expense of field of view.

The large baseline is beneficial for long-range accuracy but increases the
normal minimum usable stereo distance. Do not assume that the camera can
measure an object immediately in front of its enclosure. Extended disparity,
lower stereo resolution, and disparity shift can reduce the minimum range, but
each changes accuracy, field of view, compute load, or maximum measurable range.

Depth images use unsigned 16-bit values. A value of zero represents invalid or
unknown depth and must never be interpreted as an object at zero distance.

## 2. Recommended system architecture

One DepthAI process should own the physical camera and create one pipeline that
produces all required streams. Do not open RGB from one process and depth from a
second process on the same OAK device.

```mermaid
flowchart TD
    A[OAK-D Long Range sensors] --> B[On-camera RVC2 pipeline]
    B --> C[Rectified RGB and stereo depth]
    C --> D[USB 3]
    D --> E[DepthAI ROS driver]

    E --> F[RGB image topic]
    E --> G[Aligned depth topic]
    E --> H[CameraInfo and TF]

    F --> I[Object-detection model]
    I --> J[2D detections]
    G --> K[Detection and depth fusion]
    J --> K
    H --> K

    K --> L[Class, confidence, distance, XYZ]
```

The on-camera RVC2 performs sensor synchronization, rectification, disparity,
and depth generation. The host receives ROS messages and performs AI inference,
distance fusion, visualization, recording, or robot control.

## 3. Functional ROS interfaces

Native topic names depend on the DepthAI ROS driver version, node name,
namespace, and compatibility mode. Discover the actual names at runtime and
remap them to stable application-facing names.

Suggested stable interface:

| Topic | ROS message | Purpose |
|---|---|---|
| `/camera/rgb/image_raw` | `sensor_msgs/msg/Image` | RGB input for AI inference |
| `/camera/rgb/camera_info` | `sensor_msgs/msg/CameraInfo` | RGB calibration and intrinsics |
| `/camera/depth/image_rect_raw` | `sensor_msgs/msg/Image` | Rectified or RGB-aligned depth |
| `/camera/depth/camera_info` | `sensor_msgs/msg/CameraInfo` | Depth calibration and intrinsics |
| `/camera/detections` | `vision_msgs/msg/Detection2DArray` | Object classes, confidence, and 2D boxes |
| `/camera/spatial_detections` | application-defined or DepthAI spatial message | Detection plus distance or XYZ |
| `/tf` and `/tf_static` | `tf2_msgs/msg/TFMessage` | Camera frames and calibrated transforms |

Possible optional outputs include rectified left/right images, disparity,
point clouds, IMU data, diagnostics, compressed images, and model passthrough
images. Publish only what the application consumes.

## 4. Install the DepthAI ROS driver on Jazzy

Start with a working ROS 2 Jazzy installation:

```bash
source /opt/ros/jazzy/setup.bash
echo "$ROS_DISTRO"
```

For Humble and Jazzy, Luxonis uses the v3 package names with the `_v3` suffix.
The current official installation sequence is:

```bash
sudo apt install ros2-testing-apt-source
sudo apt update
sudo apt install ros-jazzy-depthai-ros-v3
```

The ROS testing repository is useful when the latest compatible binary has not
yet reached the stable ROS repository. For controlled or production systems,
pin and validate the selected package versions before deployment.

Reconnect the camera after installing the required udev rules or packages.
Then verify that Linux can see the OAK device:

```bash
lsusb
lsusb -t
```

After the DepthAI firmware is loaded, a USB OAK commonly enumerates as an Intel
Movidius device. Confirm that `lsusb -t` reports a SuperSpeed connection rather
than 480 Mbit/s USB 2.

## 5. Start an RGB-D pipeline

Load ROS and launch the Jazzy v3 driver:

```bash
source /opt/ros/jazzy/setup.bash
ros2 launch depthai_ros_driver_v3 driver.launch.py
```

The default driver launch can include an RGB-D pipeline and a spatial neural
network. For a host-side AI architecture, use a parameter file that selects an
RGB-D pipeline but disables the driver's neural-network stage. This prevents an
unneeded default model from consuming RVC2 resources.

Conceptual parameter structure:

```yaml
/**:
  ros__parameters:
    driver:
      i_usb_speed: SUPER
      i_publish_tf_from_calibration: true
    pipeline_gen:
      i_pipeline_type: RGBD
      i_nn_type: none
      i_enable_diagnostics: true
```

Launch with an external file:

```bash
ros2 launch depthai_ros_driver_v3 driver.launch.py \
  params_file:=/absolute/path/oak_d_lr_rgbd.yaml
```

Parameter names and available values can change between releases. Confirm them
against the driver version installed on the machine:

```bash
ros2 pkg prefix depthai_ros_driver_v3
ros2 launch depthai_ros_driver_v3 driver.launch.py --show-args
ros2 param list /oak
ros2 param dump /oak
```

If the actual node name is not `/oak`, obtain it with `ros2 node list`.

## 6. Discover and validate the streams

List the camera nodes and topics rather than assuming their names:

```bash
ros2 node list
ros2 topic list -t | sort
```

Identify the RGB, depth, and CameraInfo topics. Then check their rates:

```bash
ros2 topic hz <rgb-image-topic>
ros2 topic hz <depth-image-topic>
```

Inspect one message from each stream:

```bash
ros2 topic echo <rgb-image-topic> --once \
  --field encoding

ros2 topic echo <depth-image-topic> --once \
  --field encoding
```

For distance work, the depth stream is commonly `16UC1`. Confirm the unit and
scale for the selected driver configuration. OAK depth is normally expressed
in millimetres, but an application should verify this with an object at a known
distance before making control decisions.

Frame rate alone is not proof of valid depth. Also verify:

- image width and height are nonzero;
- depth contains nonzero pixels;
- timestamps continue advancing;
- RGB and depth timestamps are sufficiently close;
- CameraInfo is present;
- the depth image is aligned with the image used for detection;
- the measured distance agrees with a physical reference.

Visualize the driver output when a desktop is available:

```bash
ros2 launch depthai_ros_driver_v3 driver.launch.py use_rviz:=true
```

For a remote or headless computer, use ROS networking to visualize on another
machine, record a rosbag, or publish a compressed diagnostic preview.

## 7. Choose where AI inference runs

### Option A: Host-side inference

The ROS driver publishes RGB images. A separate ROS node converts each image to
the AI runtime's input tensor, executes the model, applies post-processing, and
publishes `vision_msgs/msg/Detection2DArray`.

This approach works with:

- ONNX Runtime;
- TensorRT;
- Qualcomm QNN;
- OpenVINO;
- TensorFlow Lite;
- PyTorch;
- OpenCV DNN;
- vendor-specific CPU, GPU, or NPU runtimes.

Advantages:

- the model is independent of the camera firmware;
- host accelerators can be used;
- model conversion and debugging are usually simpler;
- the same detector can consume recorded ROS data.

Tradeoffs:

- RGB frames must cross USB and enter host memory;
- image conversion may add copies and latency;
- synchronization with depth is performed on the host.

Recommended host node graph:

```mermaid
flowchart LR
    A[RGB Image] --> B[Resize and normalize]
    B --> C[AI runtime]
    C --> D[Decode and NMS]
    D --> E[Detection2DArray]
```

The detection message should preserve the RGB message timestamp and frame ID.
That allows the fusion node to select the corresponding depth frame.

### Option B: On-camera inference

DepthAI can load a compatible neural network into the OAK pipeline and publish
normal or spatial detections. The camera can associate detections with stereo
depth before sending results to the host.

Advantages:

- reduced host CPU and accelerator usage;
- less image traffic when only detections are needed;
- tightly integrated spatial detections;
- consistent camera-side timing.

Tradeoffs:

- the model must be supported and converted for the RVC2 inference engine;
- model size and supported operators are constrained;
- development becomes more dependent on DepthAI model configuration;
- using a host NPU or GPU is no longer the main inference path.

The DepthAI ROS driver supports RGB and spatial neural-network pipeline modes.
Use this approach when the model is compatible and minimizing host workload or
USB traffic is more important than runtime portability.

### Option C: Hybrid inference

Run a lightweight detector on the OAK for candidate generation and a larger
classifier, segmenter, or tracker on the host. This can reduce host processing
while retaining a more capable second-stage model.

## 8. Align detections with depth

A 2D bounding box can be indexed directly into a depth image only when the
depth image is registered to the same optical frame and has a known relationship
to the RGB resolution.

Use one of these methods:

1. **RGB-aligned depth:** Configure the camera/driver to publish depth aligned
   to RGB. This is the simplest option for bounding-box distance.
2. **Calibrated projection:** Use both CameraInfo messages and the calibrated
   RGB-to-depth transform to project RGB pixels into the depth frame.
3. **On-camera spatial detection:** Let DepthAI associate the network output
   with depth and publish spatial results.

Do not resize the depth image independently and assume that the coordinates are
still calibrated. If resizing is required, scale the bounding-box coordinates
explicitly and preserve the original optical geometry.

## 9. Calculate robust object distance

Using the single depth pixel at the center of a bounding box is fragile. It can
land on a hole, reflective surface, background, or an object edge.

For each detection:

1. Clip the bounding box to the image bounds.
2. Select an inner region, for example the central 40-60% of the box.
3. Read all depth values in that region.
4. Remove zero values and values outside the configured operating range.
5. Require a minimum number or percentage of valid pixels.
6. Reject extreme outliers using percentiles or an interquartile-range filter.
7. Use the median as the reported Z distance.
8. Smooth the result across a short time window.
9. Mark the result stale when no recent synchronized pair is available.

Conceptual algorithm:

```python
def robust_distance_mm(depth_image, bounding_box, minimum_valid=30):
    roi = central_crop(depth_image, bounding_box, fraction=0.5)
    values = roi.reshape(-1)
    values = values[(values > 0) & (values < MAX_DISTANCE_MM)]

    if len(values) < minimum_valid:
        return None

    low, high = percentile(values, [10, 90])
    filtered = values[(values >= low) & (values <= high)]
    return median(filtered)
```

For irregular objects, instance segmentation provides a better depth mask than
a rectangular box because background pixels can be excluded.

## 10. Convert pixel and depth to 3D coordinates

Given an aligned pixel `(u, v)`, depth `Z`, and the camera intrinsic parameters
`fx`, `fy`, `cx`, and `cy` from CameraInfo:

```text
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
Z = measured depth
```

Use one consistent unit, preferably metres inside ROS geometry messages. If the
depth image is in millimetres, convert it before publishing `PointStamped` or
`PoseStamped`:

```text
Z_m = Z_mm / 1000.0
```

Transform the point into a robot, map, or world frame with TF2 only after the
camera mounting transform has been measured and published.

## 11. Synchronization strategy

The RGB frame used by the detector and the depth frame used by the fusion node
must represent approximately the same instant.

Recommended rules:

- copy the source RGB timestamp into every detection message;
- use `message_filters` approximate-time synchronization when exact matching
  is not possible;
- set a maximum timestamp difference appropriate to the target speed;
- use small queues to avoid processing old frames;
- discard depth or detections older than the configured stale-data limit;
- report the synchronization delta in diagnostics.

For slowly moving scenes, a 30-50 ms tolerance may be acceptable. Fast robots,
conveyors, or vehicles may require tighter synchronization and measured
end-to-end latency.

## 12. USB, bandwidth, and power

Use a short USB 3 cable and a SuperSpeed host port. A powered USB 3 hub is
preferable when the host cannot reliably supply the camera.

Check the negotiated speed:

```bash
lsusb -t
```

If the camera remains at USB 2 speed after the pipeline starts:

- try a different USB 3 port;
- try a shorter certified cable;
- remove passive extenders;
- use a powered USB 3 hub;
- reduce resolution or FPS;
- enable encoded or low-bandwidth streams where appropriate.

USB 2 can be forced as a compatibility fallback, but it substantially reduces
available bandwidth. It should not be the default for concurrent uncompressed
RGB and depth.

## 13. Long-range and close-range considerations

The OAK-D LR is optimized for long-range stereo. Validate the minimum reliable
distance for the selected lenses, stereo resolution, and disparity settings.
Objects closer than that range can produce zero depth, unstable measurements,
or large invalid regions.

Possible tuning tools include:

- extended disparity to reduce minimum depth;
- lower stereo resolution to reduce minimum depth;
- disparity shift when the maximum operating distance is known;
- left-right consistency checking;
- subpixel disparity for improved long-range precision;
- temporal, median, speckle, and spatial filtering.

Extended disparity and subpixel disparity may be mutually incompatible in some
configurations. Disparity shift reduces maximum range. Treat all changes as a
new calibration and validation condition.

For applications dominated by measurements below approximately one metre,
compare the OAK-D Short Range or OAK-D ToF with the OAK-D LR before selecting
the hardware.

## 14. Validation checklist

### Camera and transport

- [ ] The camera is connected at USB SuperSpeed.
- [ ] Only one process owns the OAK device.
- [ ] The camera remains stable for the required operating duration.
- [ ] RGB and depth maintain the target frame rates.
- [ ] No repeated XLink or device-disconnect errors appear.

### Calibration and geometry

- [ ] RGB and depth CameraInfo topics are present.
- [ ] TF frames are connected and use the expected optical convention.
- [ ] Depth is aligned or projected correctly into the RGB frame.
- [ ] Known-distance targets agree with reported measurements.
- [ ] Mounting transforms have been measured rather than guessed.

### AI inference

- [ ] Model input color order, dimensions, normalization, and quantization match training.
- [ ] Detection boxes are expressed in the original RGB image coordinates.
- [ ] Confidence and non-maximum-suppression thresholds are documented.
- [ ] Detection messages retain the source image timestamp.
- [ ] Inference latency is measured under sustained load.

### Distance fusion

- [ ] Zero depth is rejected as invalid.
- [ ] A minimum valid-pixel requirement is enforced.
- [ ] Median or masked depth is used rather than one center pixel.
- [ ] Results are marked stale when synchronization is lost.
- [ ] Near and far operating limits are enforced.
- [ ] Reflective, transparent, dark, textureless, and partially occluded objects are tested.

## 15. Navigation, RViz, and whether LiDAR is required

RViz is a visualization and debugging application. It is not a localization,
mapping, path-planning, or motor-control system. Navigation can run without
RViz, although RViz is extremely useful while configuring and validating the
system.

A LiDAR is not mandatory. Nav2 can consume obstacle information from
`sensor_msgs/msg/PointCloud2` produced by a depth camera, and localization can
come from visual odometry or RGB-D SLAM. LiDAR is an additional sensor that can
improve coverage and robustness.

### Camera-only navigation architecture

```mermaid
flowchart TD
    A[OAK-D LR RGB, depth, and IMU] --> B[DepthAI ROS driver]
    B --> C[Visual odometry or VIO]
    B --> D[Depth point cloud]
    B --> E[RGB-D SLAM]

    C --> F[odom to base_link]
    E --> G[map to odom and occupancy map]
    D --> H[Nav2 obstacle or voxel layer]
    F --> I[Nav2]
    G --> I
    H --> I
    I --> J[Velocity commands]
```

Typical software roles:

| Component | Role |
|---|---|
| DepthAI ROS driver | Publishes synchronized RGB, depth, CameraInfo, TF, IMU, and optionally PointCloud2 |
| Visual odometry or VIO | Estimates short-term camera motion and provides odometry |
| RTAB-Map | Builds an RGB-D map, performs loop closure, and provides map-frame localization |
| `robot_localization` | Optionally fuses wheel odometry, IMU, and visual odometry |
| Nav2 | Maintains costmaps, plans paths, controls motion, and performs recovery behaviors |
| RViz | Displays images, depth, point clouds, TF, maps, costmaps, plans, poses, and detections |

The DepthAI ROS driver includes an RTAB-Map launch example and a VIO launch
option. RTAB-Map can combine RGB-D data with wheel odometry. A mobile robot
should normally retain wheel encoder odometry even when visual odometry is
available because the two measurements fail in different conditions.

Nav2 requires a valid transform tree rather than a particular sensor brand:

```text
map -> odom -> base_link -> camera_link -> camera optical frames
```

The localization or SLAM system normally publishes `map -> odom`. Wheel,
visual, or fused odometry publishes `odom -> base_link`. The camera mounting
transform connects `base_link` to the camera frames.

### Feeding depth into Nav2

Preferred method for a 3D depth camera:

```text
OAK depth -> PointCloud2 -> Nav2 voxel/obstacle layer
```

The Nav2 obstacle and voxel layers can accept `PointCloud2` directly. Configure
the minimum and maximum obstacle heights, marking range, clearing range, update
rate, and expected sensor frame for the robot and environment.

An alternative is:

```text
OAK depth image -> depthimage_to_laserscan -> LaserScan -> Nav2 obstacle layer
```

This produces a virtual horizontal 2D scan. It can simplify a conventional
2D Nav2 configuration but discards most of the 3D image and inherits the
camera's limited horizontal field of view. It is not equivalent to a 360-degree
LiDAR.

### When camera-only navigation is reasonable

Camera-only or RGB-D navigation can work well when:

- the environment has adequate visible texture and lighting;
- most relevant obstacles are inside the camera field of view;
- the camera remains clean and mechanically stable;
- visual odometry receives enough non-repetitive features;
- wheel odometry is available for short visual interruptions;
- the environment is validated for transparent, reflective, dark, and thin
  obstacles;
- the robot has conservative speed and stopping-distance limits.

### When LiDAR is worth adding

LiDAR is recommended when the application needs:

- wide or 360-degree obstacle coverage;
- robust localization in low-texture corridors or changing illumination;
- reliable detection beside and behind the robot;
- a conventional `slam_toolbox` and AMCL 2D navigation workflow;
- redundancy when depth or visual odometry becomes unreliable;
- operation around surfaces that passive stereo cannot consistently match.

The OAK-D LR has no active IR dot projector, so passive stereo depends on
visible scene texture and sufficient lighting. A practical high-reliability
robot can use both sensors:

```mermaid
flowchart TD
    A[OAK-D LR] --> B[RGB-D SLAM, AI, and 3D obstacles]
    C[2D LiDAR] --> D[LaserScan and 360-degree obstacles]
    E[Wheel encoders and IMU] --> F[Fused odometry]
    B --> G[Nav2]
    D --> G
    F --> G
```

In this combined architecture, object detection remains associated with the
OAK RGB and depth streams, while LiDAR strengthens navigation and obstacle
coverage. RViz displays all sources but is not required during unattended
operation.

### Navigation packages commonly used on Jazzy

```bash
sudo apt install \
  ros-jazzy-navigation2 \
  ros-jazzy-nav2-bringup \
  ros-jazzy-rtabmap-ros \
  ros-jazzy-robot-localization \
  ros-jazzy-depth-image-proc \
  ros-jazzy-depthimage-to-laserscan
```

Install only the packages used by the chosen architecture and validate their
versions together before deployment.

## 16. Recording and reproducible testing

Record the required topics so AI and depth processing can be tested without the
physical camera:

```bash
ros2 bag record \
  <rgb-image-topic> \
  <rgb-camera-info-topic> \
  <depth-image-topic> \
  <depth-camera-info-topic> \
  /tf \
  /tf_static
```

Play the recording:

```bash
ros2 bag play <bag-directory> --clock
```

Use the same bag to compare models, inference runtimes, thresholds, and distance
filters. This separates algorithm changes from scene and camera variability.

## 17. Common failure modes

| Symptom | Likely cause | Check |
|---|---|---|
| No OAK device | USB permissions, power, cable, or another owner | `lsusb`, udev rules, process list |
| Device starts then disconnects | Insufficient power or unstable cable | Powered hub, short locking cable, kernel log |
| RGB works but depth is empty | Stereo configuration, minimum range, low texture, or invalid calibration | Depth values, disparity, test scene |
| Topic has FPS but image is black | Frames contain zeros or display range is incorrect | Minimum, maximum, and valid-pixel count |
| Bounding box distance is wrong | Depth is not aligned to RGB | CameraInfo, TF, projection method |
| Distance jumps to background | Center pixel or full-box median includes background | Inner ROI or segmentation mask |
| Increasing latency | Queues are too large or processing is slower than acquisition | Queue sizes, timestamps, dropped-frame policy |
| Low FPS on USB 2 | Link bandwidth is saturated | `lsusb -t`, encoded streams, lower FPS/resolution |
| Close objects have invalid depth | Object is below the configured MinZ | Extended disparity, shift, or short-range camera |

## 18. Deployment recommendations

- Pin the tested ROS and DepthAI package versions.
- Store camera and AI parameters in version-controlled YAML files.
- Publish diagnostics for FPS, valid-depth percentage, inference latency,
  synchronization error, USB speed, device temperature, and stale data.
- Restart the camera pipeline only after repeated verified failures.
- Keep inference, fusion, and application control as separate ROS nodes.
- Use lifecycle nodes or systemd supervision when unattended operation is required.
- Never allow downstream automation to treat missing depth as a valid near target.

## References

- [Luxonis DepthAI ROS overview](https://docs.luxonis.com/software-v3/depthai/ros/)
- [DepthAI ROS driver for Humble and Jazzy](https://docs.luxonis.com/software-v3/depthai/ros/driver/)
- [DepthAI ROS driver parameters](https://docs.luxonis.com/software-v3/depthai/ros/parameters/)
- [OAK USB deployment guide](https://docs.luxonis.com/hardware/platform/deploy/usb-deployment-guide/)
- [Stereo-depth configuration](https://docs.luxonis.com/hardware/platform/depth/configuring-stereo-depth/)
- [Luxonis depth-accuracy data](https://docs.luxonis.com/hardware/platform/depth/depth-accuracy/)
- [AR0234 sensor documentation](https://docs.luxonis.com/hardware/sensors/AR0234/)
- [depthai-ros source repository](https://github.com/luxonis/depthai-ros)
- [Nav2 state estimation and sensor independence](https://docs.nav2.org/jazzy/getting_started/navigation_concepts/state_estimation/)
- [Nav2 obstacle layer](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/core_servers/costmap_2d/costmap_plugins/obstacle/)
- [Luxonis VIO and SLAM overview](https://docs.luxonis.com/overview/toplevel-features/vio_and_slam/)

