"""Fixed three-pad observations. Never calculate joint values from a photograph."""

import tkinter as tk

from ..arm_widgets import FONT, GREEN, INK, LINE, MUTED, WHITE, button, center, label
from ..balls import locate, validate_png
from .model import Board, Piece


def observe(image):
    width, height = image.width(), image.height()
    if not 1.3 <= width / height <= 5:
        raise ValueError("请横向裁剪到三个取物位，并排成一行。")
    try:
        regions = locate(image, allow_blocks=True)
    except ValueError:
        raise ValueError("没能可靠分开物品。请用浅色背景，放置正对镜头的红绿蓝球或方块。") from None
    pads = [None] * 3
    for region in regions:
        x1, y1, x2, y2 = region.box
        left, right = 3 * x1 / width, 3 * (x2 + 1) / width
        i = int(left)
        if (
            i >= 3
            or right > i + 0.98
            or left < i + 0.02
            or pads[i] is not None
            or not 0.18 <= (y1 + y2) / (2 * height) <= 0.82
            or (x2 + 1 - x1) < width * 0.035
        ):
            raise ValueError("请让每个物品完整落在一个等宽格子内，每格最多一件。")
        pads[i] = Piece(region.color, region.shape)
    return Board(tuple(pads)), regions


def review(root, raw):
    validate_png(raw)
    image = tk.PhotoImage(master=root, data=raw, format="png")
    board, regions = observe(image)
    dialog = tk.Toplevel(root, bg=WHITE)
    dialog.title("核对三个取物位 · 仅供模拟")
    dialog.transient(root)
    body = tk.Frame(dialog, bg=WHITE, padx=16, pady=14)
    body.pack(fill="both", expand=True)
    step = max(1, (image.width() + 719) // 720, (image.height() + 359) // 360)
    preview = image.subsample(step, step)
    w, h = preview.width(), preview.height()
    label(body, "请确认图中从左到右对应 1、2、3 号位", size=12, bold=True).pack(anchor="w")
    view = tk.Canvas(body, width=w, height=h, bg=WHITE, highlightthickness=0)
    view.pack(pady=10)
    view.create_image(0, 0, anchor="nw", image=preview)
    for i in (1, 2):
        view.create_line(w * i / 3, 0, w * i / 3, h, fill=INK, width=2, dash=(4, 3))
    for region in regions:
        x1, y1, x2, y2 = (v // step for v in region.box)
        view.create_rectangle(x1, y1, x2, y2, outline=GREEN, width=3)
        view.create_text(
            (x1 + x2) / 2,
            (y1 + y2) / 2,
            text=region.color + region.shape,
            fill=WHITE,
            font=(FONT, 11, "bold"),
        )
    label(body, board.describe(), bold=True, wraplength=610).pack(anchor="w")
    label(
        body,
        "只判断颜色、轮廓和所在格子。请核对空位、遮挡和种类，照片不保存。",
        color=MUTED,
        size=9,
        wraplength=540,
    ).pack(anchor="w", pady=(4, 12))
    accepted = None

    def confirm():
        nonlocal accepted
        accepted = board
        dialog.destroy()

    button(body, "重拍或取消", dialog.destroy, fill=LINE, color=INK).pack(side="left")
    button(body, "三个位置都正确", confirm).pack(side="right")
    dialog.bind("<Escape>", lambda _: dialog.destroy())
    dialog.update_idletasks()
    center(dialog, dialog.winfo_reqwidth() + 2, dialog.winfo_reqheight() + 2)
    dialog.grab_set()
    root.wait_window(dialog)
    return accepted
