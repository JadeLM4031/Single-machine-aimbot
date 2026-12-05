"""对话框渲染验证：确认长文本可滚动、无黑底黑字。"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication

from ui import dialogs, theme


def _font():
    for p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        if os.path.exists(p):
            fid = QFontDatabase.addApplicationFont(p)
            if fid >= 0:
                f = QFontDatabase.applicationFontFamilies(fid)
                if f:
                    QApplication.setFont(QFont(f[0], 9))
                    return


LONG = """KMBox 连接失败（错误码 -8997）

当前配置：IP=192.168.2.168  端口=64532  UUID=B7510C3D

本机 IP：172.27.240.153
  ⚠ 本机与盒子不在同一网段（172.27.240.153 vs 192.168.2.168）
端口 64532 探测：不通

请依次检查：
  1. 盒子是否通电、网线是否插好（网口指示灯是否闪烁）
  2. 电脑网卡 IP 是否与盒子同网段（如盒子 192.168.2.168，电脑设 192.168.2.x）
  3. config.json 里的 kmbox_ip / kmbox_port / kmbox_uuid 是否与盒子一致
  4. UUID 在盒子底部标签上，注意大小写
  5. 防火墙是否拦截了本程序

如果只是想先测试软件功能，把 config.json 的 output_mode 改成 "simulated"

额外补充说明，用于验证滚动是不是真的生效，这里故意写很多行：
  6. 检查网线是不是接到了光猫而不是交换机
  7. 网卡驱动是否正常
  8. 盒子固件版本是否过旧
  9. 是否有其他程序占用了这个端口
 10. 系统防火墙的入站规则
 11. 杀毒软件的网络防护
 12. 虚拟网卡（VMware/VirtualBox）是否干扰路由表
 13. 盒子的 LED 状态是否正常
 14. 换一根网线试试
 15. 换一个 USB 网卡试试
"""


def main():
    app = QApplication.instance() or QApplication([])
    _font()
    app.setStyleSheet(theme.APP_QSS + theme.DIALOG_QSS)

    lines = LONG.splitlines()
    dlg = dialogs.TextDialog(None, "启动失败", lines[0], "\n".join(lines[1:]).strip(), "error")
    dlg.resize(560, 420)
    dlg.show()
    QApplication.processEvents()
    out = os.path.join(ROOT, "_dlg_long.png")
    dlg.grab().save(out)
    print(f"saved: {out}")
    dlg.close()

    # 短消息
    box = dialogs._style(dialogs.QMessageBox(None))
    box.setIcon(dialogs.QMessageBox.Critical)
    box.setWindowTitle("提示")
    box.setText("找不到 kmNet 驱动文件")
    box.setStandardButtons(dialogs.QMessageBox.Ok)
    box.show()
    QApplication.processEvents()
    out2 = os.path.join(ROOT, "_dlg_short.png")
    box.grab().save(out2)
    print(f"saved: {out2}")
    box.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
