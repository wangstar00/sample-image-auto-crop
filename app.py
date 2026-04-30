import os
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from crop import (
    build_default_args,
    load_config,
    merge_config,
    normalize_output_mode,
    run_batch,
    run_input_rename,
)


OUTPUT_MODE_OPTIONS = [
    ("普通裁剪", "crop"),
    ("标准紧裁", "crop_plus"),
    ("深度紧裁", "crop_deep"),
]


class CropApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("批量自动裁剪实验样品图片 V2")
        self.root.geometry("980x720")
        self.root.minsize(920, 660)

        self.script_dir = Path(__file__).resolve().parent
        self.config_path = self.script_dir / "config.json"
        self.base_config = merge_config(load_config(self.config_path), build_default_args())
        self.is_running = False

        self.input_var = tk.StringVar(value=str((self.script_dir / self.base_config["input_dir"]).resolve()))
        self.output_var = tk.StringVar(value=str((self.script_dir / self.base_config["output_dir"]).resolve()))
        self.margin_var = tk.StringVar(value=str(self.base_config.get("margin_ratio", 0.02)))
        self.debug_var = tk.BooleanVar(value=bool(self.base_config.get("debug", False)))
        self.output_mode_var = tk.StringVar(
            value=self.label_from_output_mode(self.base_config.get("output_mode", "crop"))
        )
        self.status_var = tk.StringVar(value="就绪")

        self._build_ui()

    def _build_ui(self) -> None:
        main = ttk.Frame(self.root, padding=16)
        main.pack(fill="both", expand=True)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(6, weight=1)

        ttk.Label(
            main,
            text="批量自动裁剪实验样品图片 V2",
            font=("Microsoft YaHei UI", 16, "bold"),
        ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 12))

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

        ttk.Label(controls, text="裁剪模式").grid(row=1, column=0, sticky="w", pady=(10, 0))
        ttk.Combobox(
            controls,
            textvariable=self.output_mode_var,
            state="readonly",
            values=[label for label, _ in OUTPUT_MODE_OPTIONS],
            width=24,
        ).grid(row=1, column=1, columnspan=2, sticky="w", padx=(8, 18), pady=(10, 0))

        helper = ttk.Label(
            main,
            text=(
                "功能说明：\n"
                "1. 普通裁剪：直接按 debug 图中的绿色框裁剪，最稳，适合先看整体效果。\n"
                "2. 标准紧裁：只在绿色框基础上轻微收边，更接近普通裁剪，但能减少一点白边。\n"
                "3. 深度紧裁：使用更激进的边界收紧和右侧裁切，专门用于尽量去掉白边和横条残留。\n"
                "4. 边距比例：控制绿色框四周额外保留多少边，数值越大越松，数值越小越紧。\n"
                "5. 输出 debug 预览图：额外保存带检测框的检查图，便于核对每张图的裁剪效果。"
            ),
            foreground="#555555",
            justify="left",
            wraplength=880,
        )
        helper.grid(row=4, column=0, columnspan=3, sticky="w", pady=(0, 10))

        button_bar = ttk.Frame(main)
        button_bar.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(0, 10))

        self.run_button = ttk.Button(button_bar, text="开始批量处理", command=self.start_batch)
        self.run_button.pack(side="left")
        ttk.Button(button_bar, text="按时间重命名输入图片", command=self.rename_inputs).pack(side="left", padx=(8, 0))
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

        ttk.Label(main, textvariable=self.status_var, anchor="w").grid(
            row=7, column=0, columnspan=3, sticky="ew", pady=(8, 0)
        )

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
        return "crop"

    def label_from_output_mode(self, mode: str) -> str:
        normalized_mode = normalize_output_mode(mode)
        for option_label, option_value in OUTPUT_MODE_OPTIONS:
            if option_value == normalized_mode:
                return option_label
        return OUTPUT_MODE_OPTIONS[0][0]

    def restore_defaults(self) -> None:
        self.input_var.set(str((self.script_dir / self.base_config["input_dir"]).resolve()))
        self.output_var.set(str((self.script_dir / self.base_config["output_dir"]).resolve()))
        self.margin_var.set(str(self.base_config.get("margin_ratio", 0.02)))
        self.debug_var.set(bool(self.base_config.get("debug", False)))
        self.output_mode_var.set(self.label_from_output_mode(self.base_config.get("output_mode", "crop")))
        self.append_log("[INFO] 已恢复默认配置")

    def append_log(self, message: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"{message}\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def build_runtime_config(self) -> dict:
        runtime_config = dict(self.base_config)
        runtime_config["input_dir"] = self.input_var.get().strip()
        runtime_config["output_dir"] = self.output_var.get().strip()
        runtime_config["margin_ratio"] = float(self.margin_var.get())
        runtime_config["debug"] = bool(self.debug_var.get())
        runtime_config["output_mode"] = self.output_mode_from_label(self.output_mode_var.get())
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
        self.append_log(f"[INFO] 开始批量处理，裁剪模式={runtime_config['output_mode']}")

        worker = threading.Thread(target=self.run_batch_worker, args=(runtime_config,), daemon=True)
        worker.start()

    def rename_inputs(self) -> None:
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

        confirm = messagebox.askyesno(
            "确认重命名",
            "将按输入图片的时间顺序重命名原始图片，默认按修改时间排序。\n这个操作会直接修改输入文件夹中的文件名，是否继续？",
        )
        if not confirm:
            return

        runtime_config.setdefault("input_rename", {})
        runtime_config["input_rename"]["enabled"] = True
        runtime_config["input_rename"]["rename_only"] = True

        self.is_running = True
        self.run_button.configure(state="disabled")
        self.status_var.set("重命名输入图片中...")
        self.append_log("")
        self.append_log("[INFO] 开始按时间顺序重命名输入图片")

        worker = threading.Thread(target=self.run_rename_worker, args=(runtime_config,), daemon=True)
        worker.start()

    def run_batch_worker(self, runtime_config: dict) -> None:
        exit_code = run_batch(runtime_config, self.script_dir, log_callback=self.thread_safe_log)
        self.root.after(0, lambda: self.finish_operation(exit_code, "批量处理完成。", "批量处理"))

    def run_rename_worker(self, runtime_config: dict) -> None:
        exit_code = run_input_rename(runtime_config, self.script_dir, log_callback=self.thread_safe_log)
        self.root.after(0, lambda: self.finish_operation(exit_code, "输入图片重命名完成。", "输入图片重命名"))

    def thread_safe_log(self, message: str) -> None:
        self.root.after(0, lambda msg=message: self.append_log(msg))

    def finish_operation(self, exit_code: int, success_message: str, action_name: str) -> None:
        self.is_running = False
        self.run_button.configure(state="normal")
        if exit_code == 0:
            self.status_var.set("处理完成")
            messagebox.showinfo("完成", success_message)
        elif exit_code == 2:
            self.status_var.set("处理完成，但有部分失败")
            messagebox.showwarning("完成", f"{action_name}已结束，但有部分图片失败，请查看日志。")
        else:
            self.status_var.set("处理失败")
            messagebox.showerror("失败", f"{action_name}未完成，请查看日志。")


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
