# HumanEgo 本地控制台

本机网页进程控制台，默认监听 `127.0.0.1:8876`。

配置文件为 [`tasks.json`](tasks.json)。

## 启动

在本包目录运行。

```bash
./start_console.sh
./start_console.sh --no-auto-start
```

也可在仓库根目录运行 `./scripts/start_control_center.sh`。

从操作电脑建立端口转发，再打开控制台打印的带令牌地址。

```bash
ssh -L 8876:127.0.0.1:8876 first_robot
```
