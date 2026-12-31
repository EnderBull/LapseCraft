# LapseCraft

面向摄影师的延时后期软件，先从 Windows 上的一段无人机建筑环绕或侧飞开始。希望把 DNG 显影、独立 JPEG 调色、稳像、连续蒙版、变速和输出放进同一个工程。

**当前处于阶段 1 技术验证。** 公开仓库用于追踪方案和可重复实验，尚无桌面试用版。实拍兼容性、画质与交互体验待验。

- [项目规划](项目规划.md)说明各阶段交付范围。
- [项目开发总档](项目开发总档.md)记录进度、决策和专项入口。
- [阶段 1 记录](docs/10-阶段1技术验证记录.md)区分合成试验、设备验证与实拍结论。
- [样片与验收](docs/07-样片与验收.md)列出评价方法和待验证的目标。

## 运行技术验证

在 Windows x64 项目根目录使用 PowerShell。Rust 工具链和 MSVC 构建工具就绪后，可以先运行单元测试和合成轨迹实验。构建产物位于 `.cache/target/`。

```powershell
cargo build --locked
cargo test --locked --all-targets
cargo run --locked --quiet --example stabilization
cargo run --locked --quiet -- map tools/timeline.json
```

如需复核像素，使用 Python 3.12 的独立环境运行下列命令。验证脚本只生成数学测试图，原始输入、参考输出、逐帧清单和结果保留在 `.cache/validation/`。首次安装依赖需要网络。最后一条命令需要本地 FFmpeg，支持 libx264、prores_ks 和调色板滤镜，也可通过 `--ffmpeg` 指定程序路径。

```powershell
python -m venv .cache/venv
.\.cache\venv\Scripts\python.exe -m pip install -r tools/requirements.txt
.\.cache\venv\Scripts\python.exe tools/validate.py
.\.cache\venv\Scripts\python.exe tools/delivery.py
```

命令行小样能扫描单层目录、读取受限的 Bayer DNG 或独立彩色 JPEG，用关键帧调色并输出 16 位 PNG。其余格式由独立的 Python 和 FFmpeg 验证脚本试导。适用范围、输出复用规则和未通过项目见[实验记录](docs/10-阶段1技术验证记录.md)。

## 许可

LapseCraft 采用 [GNU General Public License v3.0 only](LICENSE)（`GPL-3.0-only`）。第三方组件、模型和素材分别遵循各自的许可。

This product includes DNG technology under license by Adobe.
