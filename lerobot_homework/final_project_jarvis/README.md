# 第 22 组 · JARVIS 井字棋与玩具钢琴

玩家可用语音选色，在井字棋对局结束时按胜、负、平触发不同旋律。项目包含彩色棋子识别、五点平面定位、抓放规划、琴键识别和电脑合成音。实体琴需要单独示教和验收。

## 离线复现

在本目录打开 Windows PowerShell，使用带 Tk 的 Python 3.13 x64。依赖版本记录在 requirements.txt。

```powershell
py -3.13 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -B -X utf8 jarvis-codex\offline.py
```

预期输出为 5 项测试通过。检查使用临时模拟关节范围、合成图像和模拟设备，覆盖取子、单格落子和整局规划的 dry-run、模拟语音选色、终局选曲、缺少琴标定时的保护及侧面和局部琴键识别。另检查合成音频头。无需硬件、模型或 API 密钥。

## 试玩和源码

可选语音功能使用 Vosk 中文小模型，将解压后的模型放入本目录下的 jarvis/models/vosk-model-small-cn-0.22/。在上述环境中运行以下命令打开无机械臂试玩界面。使用语音时需要麦克风。

```powershell
Set-Location jarvis-codex
& ..\.venv\Scripts\python.exe -X utf8 launch_chess.py --piece-demo
```

- [对局界面](jarvis-codex/jarvis_app/chess_desk.py) 与 [语音选色](jarvis-codex/jarvis_app/piece_colors.py)
- [棋子识别](jarvis-codex/jarvis_app/piece_vision.py)、[平面映射](jarvis-codex/jarvis_app/plane_map.py) 与 [动作规划](jarvis-codex/jarvis_app/plane_desk.py)
- [琴键识别](jarvis-codex/jarvis_app/toy_piano.py) 与 [音频合成](jarvis-codex/jarvis_app/stage/sound.py)

同级中文目录仅保留本项目依赖的视觉、棋局及机械臂模块，移动时请保留相对路径。

## 实机限制

公开版不附设备标定、关节范围、工位照片、模型、日志或实机批处理。离线通过不能证明真机抓放、按键或供电可靠。现场曾出现带载欠压和空夹，复测前请先排查供电。模拟范围严禁用于真机。实机需按本机装配重新核验关节限位、观察位、五点映射、抓取和琴位示教，并核对代码中的设备绑定。先托稳机械臂、清空运动区域、确认独立供电和紧急断电方式，再做只读检查与最小单关节验证。
