"""端到端验证：UUID 从配置文件 → UI 输入框 → 连接参数，全程不丢。

用法：QT_QPA_PLATFORM=offscreen python tools\\check_kmbox_config.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from app.config import Config
from app.output import KmBoxNet

ok = 0
fail = 0


def check(name, cond, detail=""):
    global ok, fail
    if cond:
        ok += 1
        print(f"  [OK]   {name}" + (f"  ({detail})" if detail else ""))
    else:
        fail += 1
        print(f"  [FAIL] {name}  {detail}")


print("=" * 70)
print("KMBox 参数流转验证")
print("=" * 70)

# ---- 1. 默认值必须带 UUID ----
c = Config()
check("Config() 默认 uuid 非空", bool(c.kmbox_uuid), f"uuid={c.kmbox_uuid!r}")
check("默认 uuid 与旧项目一致", c.kmbox_uuid == "B7510C3D", c.kmbox_uuid)

# ---- 2. 空 UUID 必须在启动时被拒 ----
try:
    Config(kmbox_uuid="")
    check("空 uuid 被拒绝", False, "居然通过了")
except Exception as e:
    check("空 uuid 被拒绝", "kmbox_uuid" in str(e), str(e)[:40])

# ---- 3. 模拟模式下不校验 ----
try:
    Config(output_mode="simulated", kmbox_uuid="", kmbox_ip="")
    check("模拟模式允许空参数", True)
except Exception as e:
    check("模拟模式允许空参数", False, str(e))

# ---- 4. 加载 config.example.json ----
ex = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                  "config.example.json")
if os.path.exists(ex):
    c2 = Config.load(ex)
    check("example.json uuid 保留", c2.kmbox_uuid == "B7510C3D", c2.kmbox_uuid)

# ---- 5. UI 往返：加载 → 显示 → 读回 ----
app = QApplication.instance() or QApplication([])
try:
    from app.runtime import RuntimeState
    from ui.window import MainWindow

    ui_cfg = Config.load(ex) if os.path.exists(ex) else Config()
    win = MainWindow(
        RuntimeState(),
        ui_cfg,
        lambda: None,          # on_start
        lambda: None,          # on_stop
        lambda c: c.save(),    # on_save
        lambda p: None,        # on_reload_model
        None,                  # on_version_changed
        None,                  # on_capabilities
        None,                  # on_mode_changed
        None,                  # on_monitor_switch
        None,                  # on_output_mode_changed
        None,                  # on_apply_model
    )
    win._sync_from_config()
    check("UI 输入框显示 uuid", win.edit_uuid.text().strip() == "B7510C3D",
          repr(win.edit_uuid.text()))
    # 模拟用户改了 uuid 后不点保存直接启动
    win.edit_uuid.setText("AABBCCDD")
    win.edit_ip.setText("10.0.0.9")
    collected = win._collect_config()
    check("UI 读回新 uuid", collected.kmbox_uuid == "AABBCCDD",
          collected.kmbox_uuid)
    check("UI 读回新 ip", collected.kmbox_ip == "10.0.0.9", collected.kmbox_ip)

    # 空 uuid + kmbox 模式 → 校验应拒绝
    win.edit_uuid.setText("")
    try:
        win._collect_config()
        check("UI 空 uuid 被拒", False, "通过了")
    except Exception as e:
        check("UI 空 uuid 被拒", "kmbox_uuid" in str(e), str(e)[:40])
except ImportError as e:
    print(f"  [SKIP] 无法导入 UI：{e}")

# ---- 6. KmBoxNet 收到的参数与配置一致 ----
out = KmBoxNet("192.168.2.168", "64532", "B7510C3D")
check("KmBoxNet 保留 uuid", out.uuid == "B7510C3D", out.uuid)
check("KmBoxNet 保留 ip", out.ip == "192.168.2.168", out.ip)
check("KmBoxNet 端口转字符串", isinstance(out.port, str), type(out.port).__name__)

print()
print(f"结果: {ok} 通过 / {fail} 失败")
sys.exit(0 if fail == 0 else 1)
