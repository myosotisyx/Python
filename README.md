# 用 NumPy 实现 OpenCLIP ViT-B-32 图文双向检索

使用课程提供的微调权重，在 CPU 上计算图像和文本的 512 维单位向量。输入一句话可以检索图片，输入一张图片可以检索已有的 caption 和 headline。默认候选库包含 10 组新闻图文。程序不生成描述，不训练权重。

## 快速运行

本地完整版已经包含模型和样例。如果使用轻量源码包，请先从课程原始压缩包中取出 `openclip.npz` 和整个 `demo_data/`，放到 `test.py` 同级目录。保留 `demo_data/images/`、`cases.json` 和 `reference.npz` 的相对位置。默认运行不需要 `data.csv`。

在项目根目录执行以下命令。实测环境为 Windows、Python 3.12.14、NumPy 2.3.5 和 Pillow 13.0.0。

```bash
python -m pip install -r requirements.txt
python test.py --check
python test.py --text "ice cream" --output results
python test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg" --output results
python test.py
```

- 文搜图会输出最匹配的图片路径。上例返回以 `n24_0001e992` 开头的图片。
- 图搜文会输出图注和标题。上例的图注为 “A panda relaxing at the Chengdu Research Base of Giant Panda Breeding.”
- 加上 `--output results` 可在 `results/text/` 或 `results/image/` 查看图片、配套文字和含余弦分数的 JSON。重复查询同一方向会覆盖上一次导出。
- 无参数运行进入交互模式。待候选库计算完毕，输入文字、图片路径或带前缀的 `text:ice cream`、`image:路径`，输入 `q` 退出。多次查询可以复用候选特征。

## 实现

| 文件 | 功能 |
| --- | --- |
| `preprocess_image.py`、`preprocess_text.py` | 保留课程提供的图像缩放、裁剪、归一化及 BPE 分词 |
| `image_encoder.py` | 练习 01–06。图像分块、拆分注意力头、稳定 softmax、残差、CLS 池化、投影与归一化 |
| `text_encoder.py` | 练习 07。12 层因果注意力、首个 EOT 池化与投影 |
| `clip.py` | 练习 08–09。余弦相似度矩阵与对称对比损失 |
| `test.py` | 保留课程测试入口、交互查询和结果导出 |
| `experiments/compare.py` | 补充实验，比较图注与标题对检索的影响 |

图像分支将 224×224 图像切为 49 个 32×32 的图块，加上 CLS 后有 50 个位置。文本分支保留 77 个位置。两个分支各有 12 层 Transformer，分别使用 12 头和 8 头注意力，每头 64 维。图像向量乘以文本向量的转置得到相似度矩阵，按行选文本，按列选图片。对比损失使用权重中的温度参数缩放分数，分别计算两个方向的交叉熵后取平均。

## 验证和复现

`python test.py --check` 检查词元编号，比较自行计算的图像和文本向量与独立 FP32 参考值，检查损失，并运行教师指定的 5 次文搜图和 5 次图搜文。实测 10/10 通过，图像和文本的最大绝对误差分别约为 4.545e-7 和 2.310e-7，对称损失约为 1.2922e-5。不同环境的浮点尾数可能略有变化。

```bash
python experiments/compare.py
```

该脚本对同一组 10 个样例逐一做双向查询。T2I 表示文搜图，I2T 表示图搜文。编号从 1 开始，与 cases.json 的 gallery 顺序一致。分差为正确配对分数减去最高错误项分数。

| 文本组成 | 文搜图 Top-1 | 平均分差 | 图搜文 Top-1 | 平均分差 |
| --- | ---: | ---: | ---: | ---: |
| 图注 + 标题 | 10/10 | 0.1625 | 10/10 | 0.1673 |
| 仅图注 | 10/10 | 0.1658 | 10/10 | 0.1679 |
| 仅标题 | 6/10 | 0.0433 | 8/10 | 0.0523 |

课程样例经过筛选，以上结果仅用于检查实现和观察样例内的变化。完整版中的 `data.csv` 含 20,000 条来源记录。原框架的 `--full-gallery` 另需上级目录中的 `datasets/sources.csv`、配套图片及 `openclip_teacher/runs/current/gallery.npz`。课程压缩包未提供这些材料。样例已完整，直接运行即可，原始 `demo_data/rebuild.py` 依赖额外文件，不能单独恢复教师参考值。

模型文件 SHA-256 为 `462e438871d75a33e1d98ad7c02101d1e6b31476214167fc79747f4030a964bd`。

