import os
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from crop import build_default_args, load_config, merge_config, run_batch


OUTPUT_MODE_OPTIONS = [
    ("普通矩形裁剪", "crop"),
    ("白底精细抠边", "mask_white"),
    ("透明背景 PNG", "mask_transparent"),
]


class CropApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("实验样品图片自动裁剪 V2")
        self.root.geometry("860x620")
        self.root.minsize(800, 560)

        self.script_dir = Path(__file__).resolve().parent
        self.config_path = self.script_dir / "config.json"
        self.base_config = merge_config(load_config(self.config_path), build_default_args())
        self.is_running = False

        self.input_var = tk.StringVar(value=str((self.script_dir / self.base_config["input_dir"]).resolve()))
        self.output_var = tk.StringVar(value=str((self.script_dir / self.base_config["output_dir"]).resolve()))
        self.margin_var = tk.StringVar(value=str(self.base_config.get("margin_ratio", 0.02)))
        self.debug_var = tk.BooleanVar(value=bool(self.base_config.get("debug", False)))
        self.output_mode_var = tk.StringVar(
            value=self.label_from_output_mode(self.base_config.get("output_mode", "mask_transparent"))
        )
        self.status_var = tk.StringVar(value="就绪")

        self._build_ui()

    def _build_ui(self) -> None:
        main = ttk.Frame(self.root, padding=16)
        main.pack(fill="both", expand=True)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(6, weight=1)

        title = ttk.Label(main, text="批量自动裁剪实验样品图片 V2", font=("Microsoft YaHei UI", 16, "bold"))
        title.grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 12))

        ttk.Label(main, text="输入文件夹").grid(row=1, column=0, sticky="w", pady=6)
        ttk.Entry(main, textvariable=self.input_var).grid(row=1, column=1, sticky="ew", padx=(8, 8), pady=6)
        ttk.Button(main, text="选择", command=self.choose_input_dir).grid(row=1, column=2, pady=6)

        ttk.Label(main, text="输出文件夹").grid(row=2, column=0, sticky="w", pady=6)
        ttk.Entry(main, textvariable=self.output_var).grid(row=2, column=1, sticky="ew", padx=(8, 8), pady=6)
        ttk.Button(main, text="选择", command=self.choose_output_dir).grid(row=2, column=2, pady=6)

        controls = ttk.LabelFrame(main, text="处理参数", padding=12)
        controls.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(10, 8))
        controls.columnconfigure(3, weight=1)

        ttk.Label(controls, text="边距比例").grid(row=0, column=0, sticky="w")
        ttk.Entry(controls, width=10, textvariable=self.margin_var).grid(row=0, column=1, sticky="w", padx=(8, 18))
        ttk.Checkbutton(controls, text="输出 debug 预览图", variable=self.debug_var).grid(row=0, column=2, sticky="w")

        ttk.Label(controls, text="输出模式").grid(row=1, column=0, sticky="w", pady=(10, 0))
        output_mode_box = ttk.Combobox(
            controls,
            textvariable=self.output_mode_var,
            state="readonly",
            values=[label for label, _ in OUTPUT_MODE_OPTIONS],
            width=24,
        )
        output_mode_box.grid(row=1, column=1, columnspan=2, sticky="w", padx=(8, 18), pady=(10, 0))

        helper = ttk.Label(
            main,
            text=(
                "V2 推荐使用“透明背景 PNG”或“白底精细抠边”。"
                "这样可以减少白边，同时避免继续缩裁剪框时把样品边缘吃掉。"
            ),
            foreground="#555555",
            wraplength=760,
        )
        helper.grid(row=4, column=0, columnspan=3, sticky="w", pady=(0, 10))

        button_bar = ttk.Frame(main)
        button_bar.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(0, 10))

        self.run_button = ttk.Button(button_bar, text="开始批量处理", command=self.start_batch)
        self.run_button.pack(side="left")
        ttk.Button(button_bar, text="打开输出目录", command=self.open_output_dir).pack(side="left", padx=(8, 0))
        ttk.Button(button_bar, text="恢复默认配置", command=self.restore_defaults).pack(side="left", padx=(8, 0))

        log_frame = ttk.LabelFrame(main, text="运行日志", padding=8)
        log_frame.grid(row=6, column=0, columnspan=3, sticky="nsew")
        log_frame.rowconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)

        self.log_text = tk.Text(log_frame, wrap="word", font=("Consolas", 10))
        self.log_text.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=scrollbar.set, state="disabled")

        status_bar = ttk.Label(main, textvariable=self.status_var, anchor="w")
        status_bar.grid(row=7, column=0, columnspan=3, sticky="ew", pady=(8, 0))

    def choose_input_dir(self) -> None:
        selected = filedialog.askdirectory(initialdir=self.input_var.get() or str(self.script_dir))
        if selected:
            self.input_var.set(selected)

    def choose_output_dir(self) -> None:
        selected = filedialog.askdirectory(initialdir=self.output_var.get() or str(self.script_dir))
        if selected:
            self.output_var.set(selected)

    def open_output_dir(self) -> None:
        path = Path(self.output_var.get()).expanduser()
        path.mkdir(parents=True, exist_ok=True)
        os.startfile(str(path.resolve()))

    def output_mode_from_label(self, label: str) -> str:
        for option_label, option_value in OUTPUT_MODE_OPTIONS:
            if option_label == label:
                return option_value
        return "mask_transparent"

    def label_from_output_mode(self, mode: str) -> str:
        for option_label, option_value in OUTPUT_MODE_OPTIONS:
            if option_value == mode:
                return option_label
        return OUTPUT_MODE_OPTIONS[-1][0]

    def restore_defaults(self) -> None:
        self.input_var.set(str((self.script_dir / self.base_config["input_dir"]).resolve()))
        self.output_var.set(str((self.script_dir / self.base_config["output_dir"]).resolve()))
        self.margin_var.set(str(self.base_config.get("margin_ratio", 0.02)))
        self.debug_var.set(bool(self.base_config.get("debug", False)))
        self.output_mode_var.set(self.label_from_output_mode(self.base_config.get("output_mode", "mask_transparent")))
        self.append_log("[INFO] 已恢复默认配置")

    def append_log(self, message: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"{message}\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def build_runtime_config(self) -> dict:
        output_mode_value = self.output_mode_var.get()
        output_mode_value = self.output_mode_from_label(output_mode_value)

        runtime_config = dict(self.base_config)
        runtime_config["input_dir"] = self.input_var.get().strip()
        runtime_config["output_dir"] = self.output_var.get().strip()
        runtime_config["margin_ratio"] = float(self.margin_var.get())
        runtime_config["debug"] = bool(self.debug_var.get())
        runtime_config["output_mode"] = output_mode_value
        return runtime_config

    def start_batch(self) -> None:
        if self.is_running:
            return

        try:
            runtime_config = self.build_runtime_config()
        except ValueError:
            messagebox.showerror("参数错误", "边距比例必须是数字，例如 0.02。")
            return

        if not runtime_config["input_dir"]:
            messagebox.showerror("参数错误", "请选择输入文件夹。")
            return
        if not runtime_config["output_dir"]:
            messagebox.showerror("参数错误", "请选择输出文件夹。")
            return

        self.is_running = True
        self.run_button.configure(state="disabled")
        self.status_var.set("处理中...")
        self.append_log("")
        self.append_log(f"[INFO] 开始批量处理，输出模式={runtime_config['output_mode']}")

        worker = threading.Thread(target=self.run_batch_worker, args=(runtime_config,), daemon=True)
        worker.start()

    def run_batch_worker(self, runtime_config: dict) -> None:
        exit_code = run_batch(runtime_config, self.script_dir, log_callback=self.thread_safe_log)
        self.root.after(0, lambda: self.finish_batch(exit_code))

    def thread_safe_log(self, message: str) -> None:
        self.root.after(0, lambda msg=message: self.append_log(msg))

    def finish_batch(self, exit_code: int) -> None:
        self.is_running = False
        self.run_button.configure(state="normal")
        if exit_code == 0:
            self.status_var.set("处理完成")
            messagebox.showinfo("完成", "批量处理完成。")
        elif exit_code == 2:
            self.status_var.set("处理完成，但有部分失败")
            messagebox.showwarning("完成", "批量处理已结束，但有部分图片失败，请查看日志。")
        else:
            self.status_var.set("处理失败")
            messagebox.showerror("失败", "批量处理未完成，请查看日志。")


def main() -> None:
    try:
        root = tk.Tk()
        ttk.Style().theme_use("vista")
        CropApp(root)
        root.mainloop()
    except Exception as exc:
        try:
            fallback = tk.Tk()
            fallback.withdraw()
            messagebox.showerror("启动失败", f"应用启动失败：\n{exc}")
            fallback.destroy()
        except Exception:
            raise


if __name__ == "__main__":
    main()
