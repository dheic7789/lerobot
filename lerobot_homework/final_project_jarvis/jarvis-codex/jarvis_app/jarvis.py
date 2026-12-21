"""Single desktop entry. No API request or serial access at startup."""
import argparse
from pathlib import Path
import tkinter as tk

from .agent import ProviderError
from .arm_desk import ArmDesk
from .arm_widgets import FONT, GREEN, INK, MUTED, PAPER, RED, WHITE, button, center, label
from .deepseek_arm import DeepSeekArm
from .hearing import Hearing, load_hearing


def voice():
    model = Path("../jarvis/models/vosk-model-small-cn-0.22")
    config = {"JARVIS_ASR":"vosk","JARVIS_VOSK_MODEL":str(model),"JARVIS_TTS":"off"}
    try:
        return load_hearing(config) if model.is_dir() else Hearing()
    except (ImportError, OSError):
        return Hearing()


class Welcome:
    def __init__(self, root):
        self.root = root
        root.title("JARVIS · DeepSeek 机械臂控制")
        root.configure(bg=PAPER)
        self.card = card = tk.Frame(root,bg=WHITE,padx=32,pady=26)
        card.pack(fill="both",expand=True,padx=14,pady=14)
        label(card,"JARVIS",size=20,bold=True,color=GREEN).pack(anchor="w")
        label(card,"DeepSeek 机械臂控制",size=14,bold=True).pack(anchor="w",pady=(2,22))
        label(card,"DeepSeek API Key",bold=True).pack(anchor="w")
        self.key = tk.Entry(card,show="●",exportselection=False,font=(FONT,12),fg=INK,
                            highlightthickness=2,highlightcolor=GREEN,relief="flat")
        self.key.pack(fill="x",ipady=7,pady=(6,10))
        self.key.bind("<Return>",lambda _:self.enter())
        label(card,"密钥仅在本次运行中使用。发送指令时，文字和任务上下文会发给 DeepSeek，可能产生 API 费用。录音和图片留在本机。",
              color=MUTED,wraplength=440).pack(anchor="w")
        self.error = label(card,"",color=RED)
        self.error.pack(anchor="w",pady=6)
        button(card,"进入 JARVIS",self.enter).pack(fill="x")
        root.update_idletasks()
        center(root,max(530,root.winfo_reqwidth()),root.winfo_reqheight()+8)
        root.after_idle(self.key.focus_set)

    def enter(self):
        try:
            provider = DeepSeekArm(self.key.get())
        except ProviderError as error:
            self.error.configure(text=str(error))
            self.key.focus_set()
            return
        self.key.delete(0,"end")
        self.card.destroy()
        self.desk = ArmDesk(self.root,provider,voice())


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--confirm",action="store_true")
    mode.add_argument("--dry-run",action="store_true")
    args = parser.parse_args(argv)
    root = tk.Tk()
    if not args.confirm:
        root.withdraw()
        Welcome(root)
        root.update_idletasks()
        root.destroy()
        return
    Welcome(root)
    root.mainloop()


if __name__ == "__main__":
    main()
