# Loxi-Singer-Studio 1.0.2

[Loxinity](https://www.loxinity.com/) 的 Loxi Singer Studio 是在本机运行的零样本歌声工作站。打开应用就能编辑示例《山谷来风》，自由绘制连续 F0 音高曲线，播放旋律，或导入自己的 MIDI 与干声。Apple Silicon 版内置推理环境，首次合成时只需在模型库下载所需权重。Linux 和 Windows 版按需安装推理环境。

## First launch

Loxi Singer Studio is a local desktop editor for SoulX-Singer. Choose your platform on [Releases](https://github.com/Soul-AILab/SoulX-Singer/releases). Extract the Linux archive, install the Windows executable, or drag the macOS app into Applications. Switch the interface language in Settings → Language. Use Quick start to check or install the local runtime and download the singing model. You can close the Model Library and keep editing during setup. Press F4 to toggle the lower editor or double-click a clip to show it. The stereo peak meter opens Master FX. Master inserts apply to playback and mix exports, with dry and stem exports bypassing the bus. Settings → Model loading controls when to unload the last models. Recordings, scores and inference stay on your device. Model downloads need an internet connection. The bundled reference voices have separate license terms in [NOTICE](NOTICE).

For a Studio-managed voice conversion model, choose **Model Library → Voice conversion → Manage → Check for voice conversion model updates**, then **Update model** (or **Download** on a fresh install). Studio only checks Hugging Face on request. It verifies the pinned download and tensor layout before switching. To switch back, choose **Restore default voice conversion model**. Existing audio and manually linked checkpoints are untouched.

New SVS and SVC installs use the [public MeanFlow checkpoints](https://huggingface.co/Soul-AILab/SoulX-Singer/commit/ecbb8cd605dcd557e15637b3327230cd933dcad8). Under **Inference → Advanced settings**, set editing, final rendering and voice conversion to 1, 2, 4 or 8 steps independently. All default to 4. CFG Scale is shown as “Built in” for these models. With the original CFM weights, you can still adjust the step count and CFG Scale or choose **Update model** in the model library. Linux users with compatible AMD GPUs can opt into ROCm 6.4 (experimental). Quick Start and Model Library share the same model source. The Chinese UI and systems set to China default to Auto. Large files use measured block speeds to select between hf-mirror.com and Hugging Face. Select Hugging Face to use the official source only.

Choose Chinese or English when transcribing a vocal. The new track uses MIDI synthesis and retains the original F0 contour. Switch to F0 synthesis in the score overview to follow that contour.

On Windows, Studio includes Python 3.10 and uv. On Windows 11 25H2 x64, Quick Start can recommend **AMD · ROCm 10.1.0 (experimental)** for [compatible Radeon and Ryzen graphics](https://rocm.docs.amd.com/en/docs-10.1.0/compatibility/compatibility-matrix.html). Install the matching driver first. Studio creates a separate Python 3.12 environment and downloads packages for the detected GPU architectures. A single architecture requires about 1.43–1.62 GB of AMD packages plus Python and other dependencies. To upgrade from 7.2.1, select the new runtime in Model Library and click Install runtime. The old environment is preserved. Studio checks GPU computation before switching. We have not completed end-to-end testing on a physical Windows AMD GPU. Quick start and the Model Library offer **China mirrors first** (default, falls back to official sources) and **Official only** for runtime downloads. The model source is independent. If CUDA validation fails, update the NVIDIA driver or choose CPU.

## 安装推理环境

- 在「快速开始」或「模型库 → 共用推理环境」选择「国内镜像优先」或「仅官方源」。选择会保存，模型权重仍使用上方独立的下载源。Windows 安装包自带 uv 和 Python 3.10，AMD 实验环境另用 Python 3.12。Linux 会先查找 Python 3.10，找不到时由 uv 下载。
- 国内模式优先从阿里云下载 Python 依赖，uv 需要下载 Python 时优先用 npmmirror。Windows 的 CPU 和 CUDA 版 PyTorch 和 torchaudio 通过阿里云、南京大学镜像分块下载，按 PyTorch 官方 SHA-256 校验。Linux 的 PyTorch 使用南京大学或上海交大镜像。镜像下载失败会尝试官方源。
- 自动推荐会参考 NVIDIA 驱动版本。Windows 从 570.65、Linux 从 570.26 起推荐 CUDA 12.8。Windows 从 452.39、Linux 从 450.80.02 起的较旧驱动推荐 CUDA 11.8。更旧或无法识别时默认 CPU。这是安装建议，实际兼容性以验证为准。安装 CUDA 版后会执行一次 GPU 半精度矩阵计算。无需单独安装 CUDA Toolkit。
- Windows 大文件下载中断后，选择相同环境再次安装即可复用完整分块。安装异常时可在模型库查看日志，或检查用户数据目录中的 `runtime-install.log`。Windows 默认为 `%LOCALAPPDATA%\Loxi Singer Studio`，旧版用户可能仍使用 `SoulX Singer Studio`。

## 反馈问题 / Diagnostics

遇到问题后打开「设置 → 诊断报告…」，检查预览内容后保存为文本。反馈时请附操作步骤、故障时间和预期结果。报告包含系统与设备信息、任务类型、部分推理参数和错误位置。应用不会自动上传。可以使用「打开日志文件夹」找到实际数据目录，包括沿用旧名称的升级安装。

- `diagnostics.log` 记录近期事件，达到 128 KiB 后在下次写入时轮换，另保留一份 `diagnostics.log.1`。
- `engine.log` 为当前或最近一次推理进程的标准错误，`runtime-install.log` 为最近一次环境安装或验证日志。重试可能覆盖原始日志。只有排查需要时才单独提供，请先移除敏感信息和个人路径。请勿发送整个数据目录。
- 默认目录为 Windows 的 `%LOCALAPPDATA%\Loxi Singer Studio`、macOS 的 `~/Library/Application Support/Loxi Singer Studio`、Linux 的 `~/.local/share/loxi-singer-studio`。Linux 遵循 XDG_DATA_HOME。

Open **Settings → Diagnostics** to review and save a local report. Include the time of the issue and the steps to reproduce it. Raw logs may contain local paths. Review them before sharing. Studio does not upload reports.

## 打开工程

双击 `.sxstudio` 文件，或把它拖进工作台。Studio 已启动时会在原窗口打开。若工程有未保存的修改，可选择保存、放弃修改或取消切换。请单独拖入一个工程，音频和 MIDI 文件仍按落点导入。

- macOS 将应用拖入「应用程序」。Windows 运行安装包完成关联。若系统已有其他默认程序，可在文件的「打开方式」中选择 Loxi Singer Studio。
- Linux 解压后先启动一次应用，移动安装目录后再启动一次。桌面关联仅写入当前用户目录，需要系统提供 `update-mime-database` 和 `update-desktop-database` 或 `xdg-mime`。

## 1.0.2 快速上手

- 长 MIDI 片段按最多 60 秒的乐句合成，优先在至少半秒的休止处分句，尽量保留同一字的转音。SVC 换声时，不足 30 秒的人声整段处理。更长的录音按无声基频区间分段，通常每段 15 到 30 秒。上下文计入 30 秒限制，尾段和停顿附近的段落可能更短。

- 合成过程中也可以进入「推理设置」。更改从下一次推理生效，正在运行的任务会继续。性能评测需要等待当前任务结束。
- 播放时若音频输出队列连续一秒没有进展，工作台会尝试重新打开同一输出设备，从停顿处继续。若短时间内再次停顿，工作台会停止播放并提示检查「设置 → 音频设备」。

- 首次启动先到「快速开始」。可在这里安装或验证推理环境，同时下载合成模型，也可以先进入编辑器试听钢琴。之后可从「设置 → 快速开始」重新打开。直接打开工程时会跳过引导。
- Windows、macOS 和 Linux 默认将模型保存在用户数据目录的 `models` 中。首次启动可在下载前更改位置。
- 在「快速开始」或「模型库 → 模型位置」选择专用目录，例如 `D:\LoxiModels`。已有模型可选择「迁移已有模型」，复制并校验成功、保存设置后才清理原文件。「仅切换目录」保留原文件。手动指定的权重、未完成的分块、推理环境和工程缓存不随之迁移。
- 下载源可选AUTO、ModelScope、HF-Mirror 或 HuggingFace。自动模式对大文件分块测速，失败时尝试备用入口。多个入口指向同一个 CDN 时优先使用其中较快的入口。将鼠标悬停在进度条上可查看当前传输主机。模型下载跟随系统网络设置。
- 环境验证和推理使用 Studio 用户数据目录下的独立缓存（`numba-cache` 和 `cache`），不修改系统环境变量。缓存写入检查失败时自动尝试 `fallback` 目录。加载某个阶段超过 60 秒时，可通过「设置 → 诊断报告」查看阶段信息。
- 模型库支持并行下载，每项可以单独取消。关掉模型库后任务继续，顶栏数字显示正在执行的任务数。退出应用会停止任务，已完成的文件和可续传的分块会保留。
- 将分隔条拖到底部松开可收起编辑区，按 F4 或点击工具栏按钮可收起或展开。按 F11 全屏编辑钢琴卷帘。在「设置 → 模型加载」可选自动、立即卸载、空闲 1 / 5 / 10 / 30 分钟后卸载或保持加载。保持加载会复用最近一类任务的模型，切换任务、设备或退出时可能释放。内存紧张时建议使用自动或立即卸载。

- 在「设置 → 外观」切换「暗色」和「浅色」。主题立即生效，自动记住上次选择。

- 首次保存和另存为后，右上角显示工程文件名（不含扩展名）。在「工程」菜单里手动改名后，普通保存保留自定义名称。切换轨道或点击末尾空白处时，编排区保持原有时间比例，录音时仍可自动扩展。

- 在「设置 → 界面语言 / Language」选择简体中文、English 或跟随系统。需要切换时可选「立即重启」或「稍后重启」。立即重启前会提示保存修改，重启后重新打开已保存的工程。默认使用中文，切换界面语言不会翻译现有工程名、歌词或修改演唱语言。
- MIDI 歌声轨第二行可切换「人声 / 钢琴」，音频轨按源文件显示单声道、立体声或混合。左右平衡在效果器之后调节，C 为居中，L / R 为左右偏移。播放时拖动音量或声像推子可实时监听，松开记为一次修改。双击推子恢复 100% 音量或居中声像。双击音量数字可输入 0–200 的整数，回车确认，Esc 取消。设置随工程保存，影响监听与混音导出，导出当前片段干声时跳过。
- 在桌面端「设置 → 音频设备」选择系统识别的 MIDI 输入，可接收全部通道或指定 1–16。接入新键盘后点「重新扫描」，按键检查通道、音名和力度。应用后选中 MIDI 轨即可试听，按 `*` 录入或停止。录音和 MIDI 录入时也可以按空格结束并保留本次录制。每次录制生成一段单声部旋律，同时按键时后按的音会截断前一个音。力度用于试听，暂不写入歌声乐谱。

For English, choose **设置 → 界面语言 / Language → English** and choose **Restart now** or **Restart later**. Under **Settings → Audio devices**, choose your MIDI input and channel. Select a MIDI track and press `*` to start or stop recording. Space also ends a take. Drag a track header boundary to resize the track above it. Double-click a volume percentage to edit it and press Return to confirm.


- 点顶栏「MIDI 库」试听原创乐段。普通话、粤语、英语各 10 首，可按风格、语言或歌词筛选，查看 ABC 谱、另存 MIDI 或添加到工程。
- 点左侧「浏览音色库」试听、切换同一歌手的 A / B 录音。每个 MIDI 轨独立设置音色。
- 点顶栏「推理设置 → 性能评测」比较本地歌声合成模式，完成后点「应用推荐」。也可点设备按钮手动选择。启动时只检测设备和可用内存，评测由你启动。
- 任务运行时，右上角的合成按钮切换为「取消任务」。在「导出」菜单中选择音频（Ctrl/⌘ + Shift + E）或 MIDI。导出音频统一使用合成人声，缺失的片段会先按当前推理设置合成。导出不含试听钢琴或节拍器。
- 「导出 → 所选轨道」沿用编排区选中的轨道。导出窗口左侧也能逐个勾选，支持全选、仅人声、按当前静音和独奏（M/S）选择、清空。工程混音默认按 M/S 勾选，人声分轨默认选择 MIDI 歌声轨和人声轨。手动勾选优先于轨道 M/S，不改变工程，静音片段仍会跳过。
- 输出方式可选「混成一个文件」或「每轨单独导出」。选择「整个工程」从零点开始，分轨末尾补齐等长。在时间尺按住 Shift 拖动或点「循环片段」后，可选择「当前循环区间」。只输出区间内的音频，无须打开循环播放，区间内无内容的轨道会跳过。「当前片段」只导出选中的片段，从片段起点开始，忽略静音并默认导出干声。勾选干声可跳过音量、声像和效果器。
- 本机录音、监听和默认导出均为 44.1 kHz。WAV、AIFF、FLAC 支持 16/24 位 PCM（默认 24 位），WAV 和 AIFF 还支持 32 位浮点。另可选择 24 或 48 kHz。分享试听可用 MP3，44.1/48 kHz 可选 192、256、320 kbps，24 kHz 可选 96、128、160 kbps。精确对齐分轨建议用 WAV 或 FLAC。
- 在音符属性中勾选「转音（延续前一字）」会自动把歌词改为 `-`，输入 `-` 也会同步勾选。转音沿用前一个字及其发音，可用右键或批量填词设置。取消勾选或输入新词即可恢复独立发音，片段首音必须有自己的歌词。

## 录音与轨道效果

- 打开带效果器的工程后，Studio 会在后台准备可听轨道和主输出，不自动播放。准备时可以先定位或按播放，播放会沿用已有进度。录音、导出、推理繁忙或预计音频占用超出预加载预算时，按播放再准备。隐藏的实时效果器宿主闲置 30 秒后释放，已缓存的轨道效果仍可复用。
- 修改片段或重新合成歌声后，正在编辑的轨道可实时处理插入效果，其他轨道复用已有缓存。合成期间提前加载插件，合成后在后台准备伴奏。手动打开的效果器窗口优先。跳转时会用播放头前最多 2 秒的音频恢复效果器状态，超长混响的尾音可能与从头播放略有差别。需要延迟补偿或实时处理超时的轨道会改用缓存播放。导出始终完整处理效果链。

- 双击音频或 MIDI 片段即可展开编辑区。向下拖到只剩约一百像素时松手可收起，F4 恢复之前的高度。浅色主题中，静音片段和被其他轨道独奏排除的片段显示为灰色虚线框。
- 右下角的 Master FX 显示左右声道采样峰值，单位为 dBFS。点电平表或 FX 窗口的 Master FX 可编辑主输出链。信号依次经过轨道效果、音量与声像、轨道求和、主输出效果。节拍器仅用于监听，在主输出效果之后加入。
- 主输出效果随工程保存，混音导出会应用这条链。单轨、片段、分轨与干声导出跳过主输出效果。导出循环区间会保留区间前的效果器预处理，再按区间裁切。

- 在「设置 → 音频设备」选一次麦克风、监听输出和 MIDI 输入。默认使用系统音频设备和电脑键盘。点轨头的录音按钮或按 `*`（也可用 Shift + 8）从播放头开始，再按一次停止。音频轨和人声轨会实时显示整段录音的波形。录制和停录后使用相同的振幅刻度，不改变音频增益。MIDI 轨显示录入中的音符。
- 点轨头的「▸ FX」展开效果链。「＋」打开本轨的效果器库，「−」或 Delete 移除选中项。取消勾选可旁通，拖动改变插入顺序，双击只打开插件原生窗口。每轨最多 16 个立体声 VST3 音频效果器。
- 在「轨道效果」点「启用 VST3」。宿主是负责运行效果器、处理音频和显示原生窗口的独立进程。Mac 和 Windows 的便携安装包复用桌面端已有的 Python 和 NumPy，只联网补装 [Pedalboard](https://spotify.github.io/pedalboard/reference/pedalboard.html)。冻结版优先复用内置或托管推理环境，缺少可用环境时才另装。兼容旧版独立宿主及 `SOULX_FX_PYTHON` 指定的解释器。
- 只扫描可信的 VST3 目录，扫描会在本机运行插件代码。每次最多并行检查三个文件，单个文件超时 30 秒。默认复用未变化的成功记录，勾选「重新扫描全部」可强制重扫。安装和扫描均显示进度并可中途停止。
- 从本机插件列表双击添加，或拖到中间的插入列表、已展开的轨头效果链。修改即时生效，关闭面板保留修改，用撤销恢复。效果器需在使用的电脑上安装，架构应与宿主一致。
- FX 面板固定到打开它的轨道。切换主工作台选区、拖动播放头、暂停或循环时，效果器窗口可以保持打开。主时间线和空格控制播放，沿用主工作台的监听、静音、独奏和音量设置。双击已插入的效果器调节原生旋钮。一次打开一个原生窗口，关闭后同步公开参数和原生状态，超过 8 MiB 的编码状态仅保存参数。保存工程、导出、切换效果链或撤销时会先关闭原生窗口同步设置。
- FX 面板打开时，本轨按 44.1 kHz、每块 1024 帧实时处理，其他轨预先处理插入效果，各轨音量和声像仍可实时调节。切换效果链或增删插件可能需要短暂准备。高延迟插件可能造成回放延迟或短暂断音，暂不支持跨轨延迟补偿。
- 实时播放时，如果插件处理超时，Studio 会临时旁通实时处理的效果器（包括同一宿主中的主输出效果），保留音量、声像和其他轨道，插件恢复后自动接回。若插件宿主退出或持续无响应，状态栏会提示本次播放已旁通的轨道。停止后重新播放可重试。旁通只影响本次监听，保存的效果链和导出设置保持不变。
- FX 面板关闭后的常规播放、录音伴听和混音导出仍按轨预渲染，末尾预留两秒混响。录制原件、当前片段干声导出和模型输入保留干声。暂不支持 VST2、乐器插件和实时输入返听。

## 触摸板缩放

钢琴卷帘和上方轨道编排各有一个「↔ 时间」按钮。点击切换为「↕ 行高」或「↕ 轨高」，此后在对应区域双指捏合、按住 Ctrl / ⌘ 滚动或点 − / + 都会调整高度。再次点击切回时间缩放。

将鼠标指针移到左侧黑白琴键或轨道头上，再在触摸板捏合，也能改变高度。按住 Alt / ⌥ 在音符区捏合或上下滚动可临时缩放高度。普通双指滑动仍用于平移。切换 MIDI 片段时保留手动设置的行高。

## 全屏编辑、查找与替换

- 拖动乐谱总览高亮区的左右把手可改变时间范围，对侧保持固定。拖中间平移，双击总览显示全段。操作不会移动播放头或修改音符。
- 点总览右侧「全屏」或按 F11 展开钢琴卷帘。保留走带和合成控制。点「退出全屏」或按 Esc 返回。
- 音符属性右侧「查找替换」默认收起。Ctrl / ⌘ + F 查找当前 MIDI 片段的歌词、拼音或音素。回车或 F3 到下一处，Shift + 回车或 Shift + F3 到上一处。切换「全工程」可以跨轨查找，包含静音片段。
- Ctrl / ⌘ + R 打开发音替换。比如搜「行」，填入 hang2，点「替换」修改当前结果的首音符。「片段全替换」只匹配完整字词或音素，一次撤销可恢复全部修改。保留原歌词，不能跨片段批量替换。
- 中英混唱时，每个音符填一个汉字或英文单词。普通话、粤语轨中的英文会自动查词典，英语轨中的汉字默认按普通话演唱。词典未收录的词可手填音素，如 `en_IH1-Z`。
- 点「发音问题」或按 Ctrl / ⌘ + Shift + F 定位。总览和卷帘用珊瑚红标记异常。手动合成会定位首个问题。后台自动合成遇到其他片段的问题时暂停并提供跳转入口。普通话「嗯」默认读 en4，也可手填 en1。

## 个人音色库

1. 选中 MIDI 轨，在「浏览音色库 → 导入歌手」填写歌手名，选择普通话、粤语或英语，一次可选多条干声。选中个人歌手后可用「添加录音」或拖入文件继续添加。录音会复制到应用数据目录的 `voices` 中，以单声道 FLAC 保存，保留采样率。支持 WAV、FLAC、MP3、OGG、AIFF，单条 0.1 秒至 10 分钟。
2. 点波形定位，拖动橙色播放头，空格暂停或继续。右键回到选段起点。侧栏参考音色也能点击定位、暂停续听，独立于工程播放头。歌词下方显示发音，紫色曲线表示实唱音高。点击歌词跳到这一字或词。
3. 拖动波形两端的手柄、按住 Shift 拖选，或输入入点和出点。试听选段，点「另存选段」生成新录音。裁剪内置录音会生成个人歌手。新录音需重新转录以对齐标注。建议只保留一句干净的独唱，转录和应用支持 60 秒以内的录音。
4. 点「转录标注」识别歌词、音符和 F0。粤语录音先用中文识别歌词，再按粤拼生成发音，口语词和多音字需核对。使用本地转录模型。核对歌词后点「应用到当前 MIDI 轨」，不会改变工程 BPM 或歌词语言。
5. 在人声轨上右键片段，或在波形下方点「添加至音色库」，可新建歌手或追加到已有个人歌手。只复制本地片段原声，不包含轨道效果和音量。需要识别歌词时再点「转录标注」。
6. 双击歌词或点「编辑歌词与发音」。每行对应一个字或单词，改词会清空旧发音，留空时自动推断，也可手填拼音、粤拼或英文音素。保存会同步更新转音，保留时值和 F0。内置及工程外部录音会另存为个人副本。需要更新当前 MIDI 轨时点「应用到当前 MIDI 轨」。
7. 点「管理」或右键歌手，可改歌手名、录音名，移除单条录音或整个歌手。移除最后一条时歌手从列表隐藏，旧工程引用的音频和标注仍保留在磁盘。内置音色仅在本机改名或隐藏，可点「恢复内置音色」还原。

## 高级推理参数

新安装默认使用 [Hugging Face 指定版本](https://huggingface.co/Soul-AILab/SoulX-Singer/commit/ecbb8cd605dcd557e15637b3327230cd933dcad8) 的权重，下载并校验歌声合成 `model-mf.pt` 和换声 `model-svc-mf.pt`。SVC 还需要 Whisper 和音高模型。已安装的原版 CFM 可继续使用，在模型库选择「更新模型」即可切换到新版。旧文件保留，可在管理菜单重新选择。

- 「推理设置 → 高级参数」分别设置 SVS 编辑试听、SVS 渲染与导出、SVC 换声，均默认 4 步，可选 1、2、4、8 步。新版的 CFG Scale 显示「模型内置」，不可修改。建议先用 2 步试听，再用 4 步渲染并比较同一段素材。
- 步数从下次推理开始生效，已有音频保留。渲染或导出会检查上次合成的模型类型和步数。参数不符时重新合成，缺少参数记录的历史工程仍可使用已保存的人声。
- 原版 CFM 可独立调节合成与换声的步数（1–128，默认 32）和 CFG Scale（0–10，默认 3.0）。0 关闭引导，过高可能失真。
- 转录人声时只需选择中文或英文。新建的 MIDI 片段默认按音符合成，同时保留原唱 F0。在钢琴卷帘勾选「使用原唱 F0」即可跟随原唱音高。歌词可在钢琴卷帘中逐字校正或批量填词。
- 定点和 MP3 导出会检查所选范围的峰值，超出 0.999 时整体降低增益，分轨使用同一增益。浮点 WAV 和 AIFF 保留原电平。需要在其他工作站重混时建议使用浮点分轨。

### AMD 显卡

Windows 11 25H2 x64 用户可以在「快速开始」或「模型库」选择 **AMD · ROCm 10.1.0（实验）**。Studio 会根据 [AMD 兼容列表](https://rocm.docs.amd.com/en/docs-10.1.0/compatibility/compatibility-matrix.html)识别 Radeon 独显及部分 Ryzen 核显。检测到可用 NVIDIA 显卡时优先推荐 CUDA。系统版本较旧或型号未匹配时，默认推荐 CPU。未识别到兼容架构时不会下载 AMD 组件。

1. 按 [AMD 兼容列表](https://rocm.docs.amd.com/en/docs-10.1.0/compatibility/compatibility-matrix.html)确认显卡和驱动（Adrenalin 26.10.41.05 或相应的专业驱动）。Studio 不会修改显卡驱动。
2. 已使用 7.2.1 的用户可在「模型库 → 共用推理环境」选择新版，点「安装环境」。升级应用本身不会自动下载新环境。安装程序会保留原有环境和模型。
3. uv 单独创建 Python 3.12 环境。[AMD 官方安装方案](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html?rocm-ver=10.1.0)提供分架构组件。Studio 按检测到的架构分块下载和校验 PyTorch 2.14.0 与 ROCm 10.1.0 组件。单一架构约 1.43–1.62 GB，多架构共用相同文件。另需 Python、通用依赖及解压空间。国内镜像设置适用于 Python 和通用依赖。
4. 通过版本、HIP 半精度矩阵和 FFT 检查后才切换推理环境。「推理设置」可选 AMD ROCm 标准 FP16 或自动推荐。安装失败后仍可使用原有环境，或安装 CPU 版。可从「设置 → 诊断报告」保存报告并检查 `runtime-install.log`。尚未完成原生 Windows AMD 显卡端到端测试。

Linux 上，兼容的 AMD 显卡可在共用推理环境中手动选择「AMD · ROCm 6.4（实验）」。需事先安装兼容驱动并有权访问 `/dev/kfd`。使用 [PyTorch 2.8 的 ROCm 6.4 软件包](https://pytorch.org/get-started/previous-versions/)。安装后实际运行一次 FP16 矩阵计算，验证通过才显示 AMD ROCm。此模式仅提供标准 FP16，未在 AMD 实卡上完成端到端验证。

## 本地性能评测

安装本地推理环境和「歌声合成」权重后，点击顶栏「推理设置 → 性能评测 → 开始评测」。默认测试检测到的 GPU，可勾选同时测试 CPU。没有可用 GPU 的机器只测 CPU。每次开始时先卸载空闲的本地模型，使用内置《山谷来风》约 3 秒、普通话 01，MeanFlow 固定 4 步，原版 CFM 固定 32 步。各模式在独立进程中运行，可随时停止。若已安装 RMVPE 则使用它提取音高。

- 「首次」是首次渲染用时，包含加载权重，不含启动解释器和初始化设备。悬停查看加载时间及三次热推理耗时。热推理保留模型与参考特征，清空成品缓存并等待 GPU 完成。推荐按照三次热推理中位数排序，差距在 8% 以内时优先考虑内存。评测检查音频长度、非静音、有限采样与有声音高占比，不能代替听感判断。
- 「内存峰值」为推理进程峰值 RSS。CUDA 峰值为 PyTorch 预留显存，另预留至少 1 GiB 余量。Metal 以约 20 毫秒间隔采样驱动分配量，可能漏掉瞬时峰值。Mac 的 CPU 与 GPU 共用内存，建议值按两者较大值加余量估计。长句、多模型常驻、驱动以及其他应用都可能改变实际需求。
- 「应用推荐」会切回自动模式并保存在本机。下次启动根据匹配的硬件、模型、解释器和当前余量重新选取通过的模式。可随时手动覆盖。转录、换声和分离不参与本次评测。
- 自动模式下，NVIDIA 和 AMD GPU 运行默认权重时采用选择性 FP16，原版 CFM 使用 FP32。短句预估分别需要 3.25 和 5 GiB 可用显存。CPU 使用 FP32。Apple Silicon 默认使用 FP32，手动开启混合精度后，默认歌声合成和换声模型均可使用。
- 合成与换声保留 FP32 旋转位置编码、扩散时间与步长、条件归一化、积分累加和声码器频谱输出。升级后不再使用 INT8、cache-dit 或旧版评测推荐。自动模式下，未启用全模型常驻时，歌声合成或换声遇到 CUDA 显存不足会释放模型并改用 CPU 全精度重试。评测时不做静默回退。
- 无需重新下载模型或手动清理缓存。旧工程中的成品音频保持原样。要更新已有音频，请选中 MIDI 片段重新「合成歌声」，按需重新渲染人声轨。换声片段请用原素材重新转换。长音频会按人声停顿和编码器的 30 秒上限分段，保留短尾音。

## 下载与升级

从 [SoulX-Singer Releases](https://github.com/Soul-AILab/SoulX-Singer/releases) 选择对应系统的安装包。应用启动时不会检查更新。选择「设置 → 检查更新…」后，Studio 才会查询 GitHub 公共发布列表，并比较带有 `studio-vX.Y.Z` 标签的正式版本。模型版本、草稿与预发布版不会触发提醒。网络失败或请求受限时可以手动打开发布页。更新需要自行下载和安装。工程文件沿用 .sxstudio 格式。首次升级时请保留原用户目录，模型、音色和设置会沿用原路径。

Windows 升级前请保存工程、退出程序并等待后台安装结束。安装器优先使用当前用户上次的安装路径，旧版通过卸载记录识别。安装器会在目标盘临时解压新版本，再替换程序文件。提示占用时，关闭相关程序后重试，无需先卸载。

### 日志和试听缓存

- `engine.log` 与 `runtime-install.log` 分别保留最近一次进程或安装的末尾记录，各不超过 2 MiB。音频解码内存缓存最多 128 MiB、64 项。
- 每个编辑窗口的 MIDI 合成试听缓存以 1 GiB、100 次为限，先淘汰较早的试听。当前片段和正在使用的音高底稿会保留，大工程可以暂时超出上限。撤销较早的修改后可能需要重新合成。关闭窗口会清理该窗口的试听缓存，下次启动会回收异常退出遗留的缓存。
- 实际录音、转成人声轨的音频、SVC 结果、分离音轨和工程旁的 `.media` 是素材。保存工程会按内容去重，但不会自动删除不同版本的素材。旧版 `renders` 目录可能被工程恢复记录引用，升级时也会保留。整理旧工程时可另存到空目录，确认新工程中的素材完整后再归档旧版本。

## 编辑与试听

- 点击轨名、左侧空白或混音控件选择轨道。当前轨的轨头高亮，白框标出选中的片段，编排栏显示轨号、轨名和片段名。切到多片段轨道时优先选播放头下的片段。
- 在钢琴卷帘上双指捏合可缩放时间轴，双指滑动可平移，按住 ⌥ / Alt 捏合可缩放音高行。也可用 ⌘ / Ctrl + 滚轮和 ⌥ / Alt + 滚轮。缩放中心跟随指针。

- 直接把片段拖到目标轨，虚线框显示落点。人声轨和音频轨可以互换素材，MIDI 片段转到另一条 MIDI 轨后使用目标音色。按 Esc 取消拖动。双击轨名直接编辑，回车确认，Esc 取消。右键轨道名称可以重命名、调整音量、静音、独奏或移动轨道。
- 完成录音或 MIDI 录入后，直接按 Delete 或退格键只删除新片段，保留轨道和之前的录制。先点轨名、片段或音符，再按 Delete 或退格键删除对应对象。选中片段后，用 Ctrl（Mac 上用 ⌘）配合 C、X、V、D 复制、剪切、粘贴到播放头或重复。Ctrl/⌘ + E 在播放头切分 MIDI 片段。Ctrl/⌘ + Z 撤销。
- 从文件管理器拖入本地音频、MIDI 或 MIDI 压缩包。落在兼容轨道的空位时按时间轴放置，按住 Alt / ⌥ 取消吸附。落在轨头或编排区外则从播放头开始。不兼容或重叠时自动新建轨道，多文件一次撤销。
- Ctrl/⌘ + I 导入 MIDI。普通 MIDI 自动填「啦」，同一声道的重叠音符会分到多个歌声轨。Ctrl/⌘ + Shift + I 导出当前片段，默认写入歌词和延音，也可以选纯音符 MIDI。保留手绘 F0、音色和多轨编排请保存工程。
- 合成后打开「设置 → 最近合成耗时」查看实际设备、输出时长、各阶段时间和缓存命中数。Apple Silicon 的自动模式优先使用 MPS。启用 CFG 时，Apple GPU、CUDA 和 CPU 都在每步分别计算有条件与无条件预测。在 Apple Silicon 上，手动开启混合精度后，默认的歌声合成和换声模型都会使用这一设置。完成合成后，Mac 上的推理进程可空闲保留十分钟。

## 多轨编排与走带

- 按住 ⌘ / Ctrl 点轨名可逐条加选或取消，Shift 连选。拖动轨名到橙色插入线，整组轨道按原顺序排列。轨名聚焦时也可用 ⌥ / Alt + ↑ / ↓ 上下移动。单击轨名或按 Esc 退出多选。
- 多选轨道后，拖动其中一个片段会一起移动这些轨道上的所有片段。要只移动几个片段，在右侧按 ⌘ / Ctrl 点选它们。最早的片段在时间零点停止。跨轨拖动时，所有目标轨必须兼容。一次撤销恢复整组位置。点击所选轨道中任一轨的 M 或 S，整组会切到该按钮的新状态，按一次撤销即可还原各轨原来的状态。重命名和删除当前轨仍只操作一轨。
- 在编排区空白处拖动可跨轨框选片段，按住 Shift 或 ⌘ / Ctrl 拖动可追加。单击空白处定位。片段可以成组移动、静音、复制、剪切、粘贴、重复或删除。跨轨粘贴以目标轨为首轨，保留片段间距和轨道间隔。
- ⌘ / Ctrl + A 根据焦点全选。点轨名后全选轨道，点编排时间线后全选所有片段，在钢琴卷帘中全选当前片段的音符，在输入框中全选文字。
- 在左侧轨名上双指捏合，或在编排区按住 ⌥ / Alt 滚动一起调节轨高。拖动轨头下沿可以单独调整该轨高度，相邻两轨的分界线控制上方轨道。双击边缘恢复到当前统一高度。单轨高度只在当前编辑会话中保留。在右侧直接捏合缩放时间轴。「轨道设置」也可调整或重置轨高。右键轨道下方空白处可添加 MIDI 歌声轨、人声轨、音频轨。
- 使用轨头的 M / S 控制试听与录音伴听。MIDI 轨默认听合成人声，未合成时临时用钢琴试听。开启自动合成后，播放会等待人声就绪。切换到钢琴的轨道只试听音符，并跳过自动合成。

上半区显示整首歌的轨道与片段，支持时间轴缩放（`Ctrl/⌘ + 滚轮` 或工具栏 `− / 全曲 / +`）与横向滚动。点片段即可在下半区编辑，拖动片段改变位置（按住 `Alt` 无吸附微调），右键菜单支持静音、在播放头切分片段、复制片段与设置循环区间。点或拖动小节尺实时定位播放头；按住 `Shift` 在时间尺拖动可划定循环播放区间，走带栏支持小节跳转（`[ / ]`）与强弱拍节拍器。轨头提供音量推子（0–200%）、静音 `M` 与独奏 `S`。

- MIDI 歌声轨的「● 录入」可以用电脑键盘演奏（A 到 K，Z / X 切换八度），本机也可选择系统已识别的 MIDI 输入设备。停止后音符与时值写入新片段。轨头可以选择参考音色。同轨所有片段共用这份 prompt 和标注，不同轨可以分别演唱主唱和和声。选择片段后可在卷帘中改词、改音、设置轨道语言。开启自动合成会依次更新可听的歌声片段。「渲染片段为人声轨」会把当前片段的歌声放到同一小节。
- 人声轨和普通音频轨各有「● 录音」。点目标轨的录音按钮，从当前播放头开始录一个新片段，点同一处停止。本机会记住音频设备设置。通过 SSH 使用 Mac 浏览器时，在浏览器顶栏允许本次录音；监听伴奏可先启用网页声音并戴耳机。录好的片段留在发起录音的轨上。
- 普通音频片段可以分离为人声轨和伴奏轨。人声片段可以换声，或提取音高并识别中文歌词成为 MIDI 轨。结果插在源轨下方，沿用源片段起点。源片段会静音，其余片段仍可播放；可在「片段」菜单恢复。
- 旧版 .sxstudio 打开后，原有音符、歌词、语言和 prompt 迁到主唱 MIDI 轨，伴奏单独成轨。保存时会把录音、自定义 prompt、渲染等素材放入工程旁的同名 .media 文件夹。保存成功后，工作站直接使用打包好的素材。移动工程请连同该文件夹一起移动。可在工程菜单中查看历史草稿。若要继续在旧版中打开原文件，请使用「另存为」。

## 从旋律与 F0 曲线到歌声

1. 打开应用，按空格试听示例。钢琴卷帘工具栏提供以下快捷工具。
   - **选择 (`V`)**：单击或框选多个音符，左右拖动改变位置、上下拖动改音高，拖音符左/右边缘改时值（单声部重叠会自动修剪邻近音符）；双击音符直接在音符上方弹出歌词框，按 `Tab / Shift+Tab` 连续跳字填词；按 `Ctrl/⌘ + L` 打开**批量填词**一次性填入整段中英文歌词（`-` 表示转音）。支持 `Ctrl/⌘ + C / X / V / D` 复制粘贴重复与方向键微调。
   - **临时取消吸附**。拖动音符或音符边缘时按住 `Alt`（Mac 上为 `Option`），可自由调整位置或时值。松开后恢复原来的吸附设置。
   - **画音符 (`B`)**：在空拍按下并向右拖拉，一笔完成音符添加与时值设定。
   - **切分 (`X` / `Ctrl+E`)**：点击音符将其切分为两段，后半段自动标记为延续前一字 `⌒`。
   - **微调 (`T`)**。有原唱或合成音高后，上下拖动音符，按音分升降整段曲线，保留颤音和滑音，不改 MIDI 音符。可先框选多个音符一起拖。按住 Alt / Option 每像素调整 1 音分，单次最多升降 100 音分。松手应用，Esc 取消。
   - **音高曲线**。转录人声后，暗线显示原唱的 50 Hz F0。新 MIDI 首次按谱合成后，暗线显示从这次歌声提取的 F0，清音处留空。用 `P` 绘制白线，`E` 局部擦除，或用「清除手绘」恢复整段基线。
   - 在乐谱总览右侧为当前片段选择合成方式。日常使用推荐 **MIDI 合成** 或 **F0 合成**。
     - 选中一组音符后拖动或用上下键移调，选中区间的实唱曲线和手绘点会一起移动。按住 Shift 加上下键移动八度。原录音不变。可撤销，移调前的合成音频不会用于新音符。
     - **MIDI 合成**按谱演唱，移调后先显示曲线预览，重新合成后以新歌声提取的音高为准，适合新建和导入的 MIDI。手绘曲线会保留，但不影响演唱。
     - **F0 合成**跟随原唱或 AI 音高，手绘白线覆盖对应位置。切回「MIDI 合成」时仍保留原唱曲线。
     - 「使用原唱 F0」仅在有原唱曲线的片段上可用。取消勾选会回到 MIDI 合成，下次手绘以 AI 音高为底稿。重新勾选可继续使用原唱曲线。手绘按落笔音高覆盖，已有实唱曲线时跳过无声区。「还原原唱曲线」可撤销曲线上的移调和手绘，音符位置与歌词保持不变。恢复操作支持撤销。旧工程只能恢复到文件里保存的曲线。
     - 旧工程中的实验模式会自动迁移。有手绘或原唱曲线时使用 F0，其他片段使用 MIDI。原有音符、歌词和曲线保留，请重新合成。
   - 新 MIDI 首次使用需要 F0 的模式时，会先按谱演唱一次以提取 AI 音高。后续修改白线会复用这条曲线，更换音色或改谱后会重新提取。
2. 进入右上角「模型库」。Mac 版使用内置环境（本地推理支持 macOS 14 或更高版本）。Linux 和 Windows 用户先安装通用环境，或按驱动推荐安装 CUDA 11.8 / 12.8 环境。使用内置音色时，只需下载「歌声合成」。「快速开始」和「模型库」共用下载源。中文界面或系统地区为中国时默认自动选源。超过 32 MiB 的文件按 8 MiB 分块，在 ModelScope、HF-Mirror 和 Hugging Face 之间按实测速度分配请求，低速重试时保留已完成的块。模型库显示速度、当前来源和预计剩余时间。文件通过 SHA-256 校验后才会安装。可切换为仅用官方源。已有权重可在各功能的「管理」中定位。
3. 点击「合成歌声」。应用按当前 BPM 将音符起点和时值换算为秒。旋律跨度在 60 秒内时整段合成，休止保留在乐谱内。更长的旋律按最长 60 秒分段，优先在换气处断开。合成保留各轨的试听选择。开启「自动合成」后，修改使用人声试听的乐谱会触发后台更新。首条请求包括模型加载，此后同一会话会复用模型和未修改乐句的结果。
4. 在「工程」菜单保存为 .sxstudio，或在「导出」菜单选择音频或 MIDI。

## 使用自己的声音

在 MIDI 轨头选择已对齐的评测集预设（普通话和英语各 25 位歌手，每位两段 44.1 kHz FLAC），或更换为自己的参考人声。点「试听」播放参考干声，再点一次即可停止。预设随应用安装，音频按 CC BY-NC 4.0 提供，来源见 NOTICE。清晰、单人、数秒长的干声最容易检查。若音频旁有同名的 SoulX JSON 标注，应用会自动关联，也可用「导入参考标注」选择其他文件。中文参考没有标注时，需在本地安装「歌声转录 → 中文识别」，工作台会先自动生成标注。

### 按功能安装本地模型

每项功能点一次「下载」即可安装所需权重。模型库会识别旧版已下载的文件和手动指定的路径，已有部分文件时点「补齐」。转录和换声共用的音高模型只需下载一次。

| 模型库入口 | 首次下载约 | 用途 |
| --- | ---: | --- |
| 歌声合成 | 2.82 GB | 用 MIDI 或 F0 合成歌声 |
| 歌声转录 | 4.16 GB | ROSVOT 提取音符，RMVPE 保留原唱 F0。支持中文识别（Paraformer）和英文识别（Parakeet TDT） |
| 换声 | 3.27 GB | 保留原唱旋律、更换音色，可按半音移调 |
| 音伴分离 | 1.72 GB | 将混音拆成人声和伴奏两轨 |

选中音频片段后点击「分离人声与伴奏」，再选中人声片段，可转录为 MIDI 与歌词，或使用 SVC 转换音色。

歌声转录默认勾选中文和英文，至少保留一种语言。只选中文约 1.69 GB，只选英文约 3.17 GB。下载选项不会删除已有权重。

已有 SoulX-Singer-Preprocess 仓库时，在「管理」中定位 ROSVOT，可选择仓库根目录或其中的 rosvot 目录，保留子目录结构。已安装的音高与识别模型可继续使用。

在人声轨上选择「转录为 MIDI 与歌词」，选择「音符、中文歌词与原唱F0曲线」或「音符、英文歌词与原唱F0曲线」。识别出的字词边界用于对齐音符，多个音符可共用同一个字。两种语言都保留 50 Hz 原唱 F0。未识别出歌词的有声音符会用「啦」或「la」占位。

如需获取新版换声模型，在「模型库 → 换声 → 管理」选择「检查换声模型更新」。只有手动检查时才会查询 Hugging Face 官方仓库。检测到同名文件 `model-svc-mf.pt` 的内容有变化后，点「更新模型」下载检查时的版本。首次安装也可以先检查，再点「下载」直接安装新版。更新需要已安装的推理环境，校验文件和模型结构后才会切换。下一次换声会使用新权重，已有的音频片段不变。要回退，选择「管理 → 恢复默认换声模型」。手动定位的外部权重不参与更新。

需要检查权重时，点「管理 → 校验并修复下载的文件」。校验会检查已下载文件的 SHA-256，按需重新下载损坏的文件。自行定位的外部文件不会被覆盖。

点击编排区「导入」中的 MIDI可打开 .mid、.midi，也可从 .zip 中选一首。普通 MIDI 以「啦」填充空词。旧 SoulX 带歌词 MIDI 的连字符沿用前一字，休止保留为空拍。卷帘顶部的乐谱总览显示全曲，浅色框对应当前可见范围。拖动框可以平移卷帘，点击框外会把该处移入视野；点卷帘标尺可移动播放头。

卷帘上方的「演唱语言」支持普通话、粤语和英语。它决定未手工标音的歌词怎样发音，随工程保存，可独立搭配任意参考音色。英语需要英文歌词，词典未收录的词可以手动填音素。

转录适用于单人干声。多轨 MIDI 按旋律轨道和通道导入；单个旋律片段中重叠的音符会提示修正。MIDI 变速会折算到工程的固定 BPM，保留实际演奏时刻。V0.2 支持每小节 2–12 个四分音符，暂未提供拍号和速度自动化曲线。音符试听使用本地键盘音色；实时歌声采用后台乐句渲染，交互延迟随设备和乐句长度变化。

## 启动与构建

发行包面向 Linux x86_64、Windows x64 和 Apple Silicon。Linux 解开 tar.gz 后启动 Loxi-Singer-Studio，Windows 运行 exe 安装，macOS 打开 dmg 后将应用拖到「应用程序」。macOS 发行包未经公证，测试分发时可在系统设置的「隐私与安全性」中允许打开。

从源码运行可使用 Python 3.10 创建虚拟环境，安装 requirements.txt 后运行 python app.py。编辑器依赖和深度学习环境独立。推理使用 PyTorch 2.8（CUDA 11.8 使用 2.7.1），自动选择 CUDA、MPS 或 CPU。设置菜单可固定设备和 CUDA 加速模式。任务串行。默认按需加载权重，空闲 90 秒后推理进程退出。下载使用固定版本和 SHA-256 校验，权重与运行环境保存在当前用户数据目录，可用 LOXI_STUDIO_HOME 更改，兼容 SOULX_STUDIO_HOME。

构建和测试步骤见 [构建说明](docs/build.md)。上游模型与使用协议见 [SoulX-Singer](https://github.com/Soul-AILab/SoulX-Singer)。
