# 网页上传与三维推理界面

地址：[http://127.0.0.1:8780](http://127.0.0.1:8780)。界面调用已有完整推理脚本和论文主实验权重，上传自己的输入即可运行。

## 使用

1. 选择或拖入当前 STEP、当前点云、目标点云。
2. 输入英文建模指令，也可以选择圆形、封闭轮廓或带内孔等指令示例。
3. 点击“开始推理”，查看文件上传进度和四个真实执行阶段。
4. 在“对照视图／当前 CAD／目标点云／输出 CAD”间切换；拖动旋转、滚轮缩放，可重置视角或全屏。
5. 查看建模操作、拉伸距离、轮廓数量和实体检查，下载 STEP 与动作 JSON。

“载入示例”会选择服务器上已有的一个真实样本；随后仍需点击“开始推理”。它会重新运行模型。不是预录视频，也不使用保存的预测代替推理。

“最近任务”可以重新打开结果；浏览器刷新也会恢复最后任务。任务链接包含 `?job=任务编号`，可以直接定位该次结果。

## 启动或重新启动

```bash
bash /home/amax/LFM/CAD-VLA-FLOW-AUTONOMOUS-20260916/run_inference_web.sh
```

默认端口 8780、GPU0，使用已有 `lfm` 环境。更换端口或显卡：

```bash
bash /home/amax/LFM/CAD-VLA-FLOW-AUTONOMOUS-20260916/run_inference_web.sh --port 8781 --gpu 1
```

默认地址为服务器本机 `127.0.0.1`。在远程电脑的浏览器访问时，需要通过已有远程连接转发对应端口；Codex 的本机网页预览可使用上述地址。保持启动终端运行即可持续使用。

## 输入与结果

- STEP 支持 `.step`、`.stp`；点云支持 NPZ、NPY、PLY、PCD、XYZ、TXT、CSV，每个文件最多 256 MB。
- 当前 STEP、当前点云和目标点云必须使用同一坐标系与毫米单位。脚本统一归一化，不自动配准。
- 模型使用有限英文词表，每次执行一个编辑动作。非法预测会显示错误并保留已有预测和日志。有效实体检查不等同于证明与目标完全一致。
- 任务串行执行，避免同时启动多个模型推理进程；排队状态在页面显示。
- 界面不依赖外部 CDN。三维网格和显示点云仅用于预览，模型仍读取原始上传文件，并按既有契约采样和编码。

每次任务保存到 `/home/amax/LFM/cad_vla_flow_runs/cad_web_inference/<任务编号>/`：上传文件在 `uploads/`，模型输出在 `output/`，三维预览在 `scene.json`，进度在 `state.json`，实际运行记录在 `run.log`。原输入、权重和历史实验不覆盖。服务重启后，未完成的任务会明确标记为中断，保留文件并允许重新提交。

完整命令行接口与模型能力边界见[完整推理说明](/home/amax/LFM/CAD-VLA-FLOW-AUTONOMOUS-20260916/INFERENCE_PAPER_ZH.md)。网页依赖已在本机环境中具备，依赖声明位于项目的 `web` 可选依赖。

## 2026-11-24 验证

真实浏览器手动上传的三个文件完整通过 GPU 推理、FreeCAD 执行、三维预览与 STEP 下载。验证任务：`68e82bff10d74b6e9235bd9928d2be26`；状态 `SUCCEEDED`，输出有效实体，未使用目标 STEP，STEP 下载为 10,443 字节。

- [浏览器验证记录](/home/amax/LFM/cad_vla_flow_runs/cad_web_inference/browser_check.json)
- [桌面界面截图](/home/amax/LFM/cad_vla_flow_runs/cad_web_inference/ui_result_desktop.png)
- [手机界面截图](/home/amax/LFM/cad_vla_flow_runs/cad_web_inference/ui_result_mobile.png)
- [本次实际输出 STEP](/home/amax/LFM/cad_vla_flow_runs/cad_web_inference/68e82bff10d74b6e9235bd9928d2be26/output/result.step)

浏览器检查覆盖实际文件选择与上传、按钮状态、真实任务完成、三维结果加载、视图切换、重置视角和下载。1440 px 与 390 px 宽度均已检查，无页面脚本错误，手机视图无横向溢出。

网页接口与相关模型回归命令：

```bash
env PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=/home/amax/LFM/CAD-VLA-FLOW-AUTONOMOUS-20260916:/home/amax/LFM/CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911/src:/home/amax/LFM:/data1/models-sht/models/repos/sonata \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  /home/amax/anaconda3/envs/lfm/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_inference_web.py tests/test_standalone_inference.py tests/test_model.py \
  tests/test_language_fixed_scale.py tests/test_sketch_executor.py tests/test_cad_validation.py
```

结果：137 passed in 6.04s，退出 0；一个上游表单解析包的弃用提示不影响运行。随后补充服务重启时上传中和排队中状态的测试，单独运行 `python -m pytest -q -p no:cacheprovider tests/test_inference_web.py`，结果为 10 passed in 0.70s，退出 0。新增 Python 文件通过 `black --check`、`isort --profile black --check-only`，浏览器脚本通过 `node --check`，启动脚本通过 `bash -n`。没有重新训练或运行全量数据评测。
