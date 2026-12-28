# 构建桌面应用

在仓库根目录执行以下步骤。编辑器使用 Python 3.10，构建器和推理环境各自独立。

## Linux x86_64

使用提供 libpython 共享库的 CPython 建立虚拟环境，安装 requirements.txt、pyinstaller==6.16.0 和 backports.tarfile==1.2.0。Ubuntu 构建机需要 libxcb-cursor0、libxcb-icccm4、libxcb-image0、libxcb-keysyms1、libxcb-render-util0、libxcb-xkb1、libxcb-util1 和 libxkbcommon-x11-0。构建器会将这些 xcb 依赖随包分发。

```bash
python -m pip install -r requirements.txt pyinstaller==6.16.0 backports.tarfile==1.2.0
python -m unittest discover -s tests -v
python scripts/build_native.py
```

dist/release 中的 tar.gz 包含桌面程序与模型安装工具。目标桌面需要 OpenGL、X11 或 Wayland 和系统字体，中文界面建议安装 Noto CJK 字体。可以在无显示器的测试机上通过 Xvfb 启动，使用 --snapshot 参数保存窗口截图。

## Windows x64 与 Apple Silicon

下载便携版构建依赖时，给 `scripts/fetch_portable.py` 添加 `--china-mirror` 可优先从阿里云下载 uv 等锁定的 PyPI 包，失败后回退官方源，使用同一份 SHA-256 校验。

scripts/portable.lock.json 固定了桌面 Python、Qt、音频库及 uv 的目标平台文件和 SHA-256。使用 Python 3.12 或更高版本运行 fetch_portable.py 和 build_portable.py；预备空的输出目录。

```bash
python scripts/fetch_portable.py win build/cache
python scripts/build_portable.py win build/cache build/windows
python scripts/fetch_portable.py mac build/cache
python scripts/build_portable.py mac build/cache build/macos
```

Windows 使用 NSIS 的 amd64-unicode 目标，PAYLOAD 指向 build/windows 的绝对路径，OUTFILE 指向要生成的 exe。安装程序创建当前用户的开始菜单和桌面快捷方式。macOS 的输出为含私有 Python 的 .app，可在 Mac 上用 hdiutil create -format UDZO -srcfolder build/macos Studio.dmg 打包。Linux 交叉打包时，xorriso 会为普通文件写入默认的 Finder 类型和创建者标记，导致 macOS 严格签名校验失败。在新生成的临时 ISO 上清除这些标记，封装为 UDIF 后再回读检查。

```bash
xorriso -as mkisofs -R -J -hfsplus -V 'Loxi Singer Studio' -o studio.iso build/macos
python scripts/mac_hfs.py --fix studio.iso
dmg dmg studio.iso Studio.dmg
dmg iso Studio.dmg readback.iso
cmp studio.iso readback.iso
python scripts/mac_hfs.py readback.iso
```

在 macOS 上运行 `bash scripts/verify_mac_dmg.sh Studio.dmg`，对只读挂载的应用和保留扩展属性的副本分别执行严格签名校验。脚本不修改已安装应用。测试包采用 ad-hoc 签名。公开分发时，使用 Developer ID Application 签名、完成 Apple 公证并把票据附到最终 DMG 后，在启用 Gatekeeper 的 macOS 14 或更新系统上执行 `bash scripts/verify_mac_dmg.sh --distribution Studio.dmg`。脚本会检查开发者签名、DMG 票据、复制后应用的分发策略以及 Gatekeeper 对镜像和应用的评估。它不会签名、提交公证、修改系统策略或上传安装包。最后用浏览器在干净的测试账户下载成品，验证首次打开和第三方插件加载。

## 真实模型验证

tests/real_desktop.py 从桌面编辑器提交合成任务，依次执行首次渲染、改一个音符、重复渲染。脚本核对音频长度、峰值、缓存命中数与播放音源。--python 指向推理解释器，--model 指向 model.pt，--out 为独立测试目录。

```bash
QT_QPA_PLATFORM=offscreen SDL_AUDIODRIVER=dummy python tests/real_desktop.py \
  --python /path/to/inference/python --model /path/to/model.pt --device cuda --out build/verify
```

Apple Silicon 便携构建另需构建机 PATH 中的 uv 和 Python 3.10。macOS 使用 Xcode 命令行工具编译原生启动程序，Linux 交叉构建前请在构建环境执行 `python -m pip install ziglang==0.13.0`。打包时请使用本次生成的 `Contents/MacOS` 和 `Info.plist`，复用早期版本的 shell 启动脚本会导致系统菜单显示 Python 进程名。脚本用 scripts/pylock.macos-arm64.toml 安装锁定的推理依赖到应用内独立的 Python 目录。交叉构建对 crcmod 使用纯 Python 实现。安装后编辑器与推理在不同进程中运行。

## V0.2 多轨链路验收

使用已安装模型的 settings.json 作输入，将 --out 指向独立测试目录。下列测试从桌面窗口提交分离、中文带词转录、歌声合成和换声任务，再保存工程、重开并检查混音。使用 SDL 虚拟设备可以在无桌面的服务器上运行。

```bash
QT_QPA_PLATFORM=offscreen SDL_AUDIODRIVER=dummy python tests/real_arrangement.py \
  --settings /path/to/settings.json --out build/verify-arrangement
```

单元测试用相同的 Qt、SDL 环境运行 `python -m unittest discover -s tests -v`。其中的录音测试使用 SDL 虚拟输入设备和 Qt 键盘事件。

## V0.2.1 连续音高验收

下面的用例在独立工程里先按谱合成，再给同一个持续音画七个半音的上滑线，并重复渲染一次。它检查 24 kHz 音频、50 Hz 实唱 F0、乐句缓存，以及保存重开后的歌声播放。使用 CUDA 和本机已安装的 SVS、RMVPE 权重。输出目录保存测试工程、歌声 WAV 和测量值 results.json。

```bash
QT_QPA_PLATFORM=offscreen SDL_AUDIODRIVER=dummy python tests/real_pitch.py \
  --settings /path/to/settings.json --out build/verify-pitch
```

## 本地发布与回退

安装包由 Soul-AILab/SoulX-Singer 的 GitHub Releases 分发，源码目录不提交二进制安装包。三个平台的构建先放入独立的临时目录，例如 `build/out`。Linux 构建时显式传入 `--out build/out`。版本号与应用、安装程序及源码标签保持一致。

以 1.0.2 为例，准备好以下三个文件，完成启动和内容检查后运行归档命令。

- `Loxi-Singer-Studio-1.0.2-linux-x86_64.tar.gz`
- `Loxi-Singer-Studio-1.0.2-macOS-arm64.dmg`
- `Loxi-Singer-Studio-1.0.2-windows-x64.exe`

```bash
python scripts/local_release.py 1.0.2 build/out
python scripts/local_release.py 1.0.2 build/out --apply
```

第一条命令只检查和预览。第二条命令复制到本地 `dist/release/1.0.2/`，生成 SHA256SUMS 并回读校验。保留按数字版本排序的最新两版。旧版本只删除校验清单对应的三份安装包及清单，保留截图、测试记录和其他文件。版本重复、文件缺失或清单不匹配时停止。脚本不访问网络。

在构建机上可进入版本目录执行 `sha256sum -c SHA256SUMS`，在 Mac 上可用 `shasum -a 256 -c SHA256SUMS`。
