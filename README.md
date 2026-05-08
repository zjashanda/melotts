# MeloTTS 本地合成目录

这个目录已整理为自包含 MeloTTS 运行目录。后续在 `melotts/` 下执行合成，不需要再依赖上级目录的脚本、模型或 Hugging Face/S3 缓存。

## 目录结构

- `.venv/`：Python 运行环境
- `vendor/MeloTTS/`：已打补丁的 MeloTTS 源码
- `models/ZH/`：中文模型 `config.json`、`checkpoint.pth`
- `models/EN/`：英文模型 `config.json`、`checkpoint.pth`
- `nltk_data/`：英文 G2P 需要的 NLTK 数据
- `texts/`：当前示例文本
- `scripts/synth.py`：推荐使用的自包含合成脚本
- `scripts/legacy/`：历史测试脚本，仅作参考
- `outputs/`：历史合成结果和压测结果

## 中文合成

```bash
cd /home/bszheng/ttsHome/melotts
./tts --language ZH --speaker ZH --text texts/test.txt --out-dir outputs/test_zh --concurrency 8 --speed 1.08 --volume 1.0
```

## 英文合成

```bash
cd /home/bszheng/ttsHome/melotts
./tts --language EN --speaker EN-US --text texts/yingwen.txt --out-dir outputs/yingwen_EN-US --concurrency 1 --speed 1.0 --volume 1.0
```

英文全部 speaker：

```bash
./tts --language EN --speaker all --text texts/yingwen.txt --out-dir outputs/yingwen --concurrency 1 --speed 1.0
```

## 输出规格

默认输出 WAV：

- 采样率：16000Hz
- 声道：单声道
- 位深：16-bit PCM

## 推荐参数

- 中文：`--speed 1.08 --concurrency 8`
- 英文：`--speed 1.0 --concurrency 1`
- 音量：`--volume 1.0` 默认不增益；可尝试 `1.1` 或 `1.15`

压测结果显示：中文 8 路并发更稳，9 路最快但 CPU/内存压力更高，不建议 10 路。
