# HumanEgo ROS 适配器

在 ROS Noetic 中读取电机反馈，并通过 ZeroMQ 桥接反馈和控制命令。

配置文件为 [`config/adapter.yaml`](config/adapter.yaml)。

## 启动

在已加载 ROS Noetic 和工作区环境的终端运行。

```bash
roslaunch humanego_ros_adapter adapter.launch
```

也可从仓库根目录运行。

```bash
./scripts/start_ros_adapter.sh
```
