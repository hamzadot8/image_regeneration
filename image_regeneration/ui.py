"""The window. Everything it shows comes from a `Session`, which does the work elsewhere."""

import signal
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk
from typing import Literal

from image_regeneration.session import Phase, Picture, Session, readouts

POLL_MS = 50
GAP = 20  # between groups, in points
SIDEBAR_WIDTH = 260
TITLE_TOP = 4
TITLE_GAP = 8  # between a picture and its title
EXPORT_SIZES = (1024, 2048, 4096)


class Window:
    """Pickers and controls on the left, target and best picture with their progress right."""

    def __init__(self) -> None:
        """Build the window around a new session."""
        self.session = Session()
        self._listed: list[Path] | None = None  # blocks that the list shows
        self.root = tk.Tk()
        self.root.title("Image Regeneration")
        self.root.geometry("1240x510")
        self.root.minsize(820, 420)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)
        self._add_styles()

        sidebar = ttk.Frame(self.root, padding=GAP, width=SIDEBAR_WIDTH)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)
        self._add_controls(sidebar)
        main = ttk.Frame(self.root, padding=GAP)
        main.grid(row=0, column=1, sticky="nsew")
        self._add_pictures(main)
        self._add_progress(main)

        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<Command-w>", lambda _: self.close())
        self.root.bind("<Return>", lambda _: self._press_default())
        self.root.createcommand("::tk::mac::Quit", self.close)
        self._refresh()
        self._poll()

    def run(self) -> None:
        """Show the window until it is closed or Ctrl+C is pressed in the terminal."""
        signal.signal(signal.SIGINT, lambda *_: self.root.after_idle(self.close))
        self.root.mainloop()

    def close(self) -> None:
        """End the run and the window."""
        # Stopping can take a second, so hide the window first.
        self.root.withdraw()
        self.root.update_idletasks()
        self.session.close()
        self.root.destroy()

    def _add_styles(self) -> None:
        style = ttk.Style(self.root)
        style.configure("Heading.TLabel", font="systemEmphasizedSystemFont")
        style.configure("Value.TLabel", font=(".AppleSystemUIFont", -22))
        surface = "systemWindowBackgroundColor"
        style.configure(
            "Blocks.Treeview", rowheight=22, background=surface, fieldbackground=surface
        )
        # Without the space for an arrow that opens a row.
        style.layout("Blocks.Treeview.Item", [("Treeitem.text", {"sticky": "nsew"})])

    def _add_controls(self, sidebar: ttk.Frame) -> None:
        sidebar.columnconfigure((0, 1), weight=1, uniform="half")
        sidebar.rowconfigure(3, weight=1)
        ttk.Label(sidebar, text="Target", style="Heading.TLabel").grid(sticky="w")
        self.choose_target = ttk.Button(sidebar, text="Choose…", command=self._choose_target)
        self.choose_target.grid(row=0, column=1, sticky="e")
        self.target = ttk.Label(sidebar, wraplength=SIDEBAR_WIDTH - 2 * GAP - 4)
        self.target.grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, GAP))

        ttk.Label(sidebar, text="Blocks", style="Heading.TLabel").grid(row=2, sticky="w")
        self.choose_blocks = ttk.Button(sidebar, text="Choose…", command=self._choose_blocks)
        self.choose_blocks.grid(row=2, column=1, sticky="e")
        self.blocks = ttk.Treeview(
            sidebar, show="tree", selectmode="none", style="Blocks.Treeview", height=3
        )
        self.blocks.grid(row=3, column=0, columnspan=2, sticky="nsew", padx=(2, 0), pady=(4, GAP))
        self.scrollbar = ttk.Scrollbar(sidebar, command=self.blocks.yview)
        self.blocks.configure(yscrollcommand=self._scroll)

        self.start = ttk.Button(sidebar, text="Start", command=self._start)
        self.start.grid(row=4, column=0, sticky="ew", padx=(0, 6))
        self.stop = ttk.Button(sidebar, text="Stop", command=self._stop)
        self.stop.grid(row=4, column=1, sticky="ew", padx=(6, 0))
        self.export_size = tk.StringVar(self.root, f"{EXPORT_SIZES[1]} px")
        self.sizes = ttk.OptionMenu(
            sidebar, self.export_size, self.export_size.get(), *(f"{n} px" for n in EXPORT_SIZES)
        )
        self.sizes.grid(row=5, column=0, sticky="ew", padx=(0, 6), pady=(12, 0))
        self.export = ttk.Button(sidebar, text="Export…", command=self._export)
        self.export.grid(row=5, column=1, sticky="ew", padx=(6, 0), pady=(12, 0))

    def _add_pictures(self, main: ttk.Frame) -> None:
        main.columnconfigure((0, 1), weight=1, uniform="half")
        main.rowconfigure(0, weight=1)
        self.target_view = PictureView(main, "Target", "right")
        self.target_view.grid(row=0, column=0, sticky="nsew", padx=(0, GAP // 2))
        self.best_view = PictureView(main, "Best so far", "left")
        self.best_view.grid(row=0, column=1, sticky="nsew", padx=(GAP // 2, 0))
        self.target_view.bind("<Configure>", self._measure)

    def _add_progress(self, main: ttk.Frame) -> None:
        self.caution = tk.Image(
            "nsimage", cnf={"source": "NSCaution", "width": 16, "height": 16}, master=self.root
        )
        self.message = ttk.Label(main, compound="left")
        self.message.grid(row=1, column=0, columnspan=2, sticky="w", pady=(GAP, 6))
        self.bar = ttk.Progressbar(main, maximum=self.session.settings.generations)
        self.bar.grid(row=2, column=0, columnspan=2, sticky="ew")
        row = ttk.Frame(main)
        row.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(12, 0))
        self.values: dict[str, ttk.Label] = {}
        # Wide enough for the longest values, so that nothing moves while they change.
        for column, (name, width) in enumerate(
            zip(readouts(None, 0), (100, 210, 110, 80), strict=True)
        ):
            row.columnconfigure(column, weight=1, minsize=width)
            ttk.Label(row, text=name).grid(row=0, column=column, sticky="w")
            self.values[name] = ttk.Label(row, style="Value.TLabel")
            self.values[name].grid(row=1, column=column, sticky="w")

    def _choose_target(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Choose a target",
            filetypes=[("Pictures", ".png .jpg .jpeg .svg")],
        )
        if path:
            self.session.choose_target(Path(path))
            self._refresh()

    def _choose_blocks(self) -> None:
        paths = filedialog.askopenfilenames(
            parent=self.root, title="Choose one or more blocks", filetypes=[("Blocks", ".png .svg")]
        )
        if paths:
            self.session.choose_blocks([Path(path) for path in paths])
            self._refresh()

    def _start(self) -> None:
        self.session.start()
        self._refresh()

    def _stop(self) -> None:
        self.session.stop()
        self._refresh()

    def _export(self) -> None:
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Export picture",
            initialfile=f"{self.session.target.stem}-blocks.png",
            defaultextension=".png",
            filetypes=[("PNG", ".png")],
        )
        if path:
            self.session.export(Path(path), int(self.export_size.get().split()[0]))
            self._refresh()

    def _press_default(self) -> None:
        """Press the blue button, as Return does in every Mac window."""
        for button in (self.start, self.export):
            if str(button["default"]) == "active":
                button.invoke()
                return

    def _scroll(self, first: str, last: str) -> None:
        """Move the scrollbar of the blocks, and show it only when they do not fit."""
        self.scrollbar.set(first, last)
        if float(last) - float(first) < 1:
            self.scrollbar.grid(row=3, column=1, sticky="nse", pady=(4, GAP))
        else:
            self.scrollbar.grid_remove()

    def _measure(self, event: tk.Event) -> None:
        self.session.view = self.target_view.room(event.width, event.height)
        self.message.configure(wraplength=2 * event.width - GAP)

    def _poll(self) -> None:
        if self.session.poll():
            self._refresh()
        self.root.after(POLL_MS, self._poll)

    def _refresh(self) -> None:
        """Show the current state of the session."""
        session = self.session
        for widget, enabled in (
            (self.choose_target, session.can_choose),
            (self.choose_blocks, session.can_choose),
            (self.start, session.can_start),
            (self.stop, session.can_stop),
            (self.sizes, session.can_export),
            (self.export, session.can_export),
        ):
            widget.state(["!disabled" if enabled else "disabled"])
        # The next step is the blue button: first Start, then Export.
        self.start.configure(
            default="active" if session.can_start and not session.can_export else "normal"
        )
        self.export.configure(default="active" if session.can_export else "normal")
        self.target.configure(text=session.target.name if session.target else "None")
        if self._listed is not session.blocks:
            self._listed = session.blocks
            self.blocks.delete(*self.blocks.get_children())
            for path in session.blocks:
                self.blocks.insert("", "end", text=path.stem)

        preparing = session.phase is Phase.PREPARING
        hint = "Preparing…" if preparing else "Press Start to rebuild the target out of the blocks"
        self.target_view.show(session.target_picture, session.picture_size, "")
        self.best_view.title.configure(
            text="Finished picture" if session.finished else "Best so far"
        )
        self.best_view.show(session.best_picture, session.picture_size, hint)

        self.message.configure(
            text=session.message, image=self.caution if session.failed else ""
        )
        if preparing and str(self.bar["mode"]) == "determinate":
            self.bar.configure(mode="indeterminate")
            self.bar.start()
        elif not preparing:
            self.bar.stop()
            self.bar.configure(
                mode="determinate", value=session.update.generation if session.update else 0
            )
        for name, value in readouts(session.update, session.settings.generations).items():
            self.values[name].configure(text=value)


class PictureView(ttk.Frame):
    """A titled picture at the top of its room, or a hint while there is none."""

    def __init__(self, parent: ttk.Frame, title: str, side: Literal["left", "right"]) -> None:
        """Show an empty picture at one side, so that narrow pictures stay next to each other."""
        super().__init__(parent)
        content = ttk.Frame(self)
        # Down a little, so that the title lines up with the one of the pickers.
        if side == "left":
            content.place(x=0, y=TITLE_TOP, anchor="nw")
        else:
            content.place(relx=1, y=TITLE_TOP, anchor="ne")
        self.title = ttk.Label(content, text=title, style="Heading.TLabel")
        self.title.grid(sticky="w", pady=(0, TITLE_GAP))
        self._canvas = tk.Canvas(
            content, highlightthickness=0, background="systemWindowBackgroundColor2"
        )
        self._canvas.grid()
        self._hint = self._canvas.create_text(0, 0, fill="systemLabelColor", justify="center")
        self._item = self._canvas.create_image(0, 0, anchor="nw")
        self._picture: Picture | None = None
        self._image: tk.Image | None = None

    def room(self, width: int, height: int) -> tuple[int, int]:
        """Return the space left for the picture when the whole view has this size."""
        return width, height - self.title.winfo_reqheight() - TITLE_TOP - TITLE_GAP

    def show(self, picture: Picture | None, size: tuple[int, int], hint: str) -> None:
        """Show a picture, or an empty area of the same size with a hint."""
        width, height = picture.size if picture else size
        self._canvas.configure(width=width, height=height)
        self._canvas.coords(self._hint, width / 2, height / 2)
        self._canvas.itemconfigure(self._hint, text=hint, width=0.8 * width)
        if picture is self._picture:
            return
        self._picture, self._image = picture, None
        if picture:
            # Unlike a PhotoImage, this shows every pixel of a Retina screen.
            self._image = tk.Image(
                "nsimage",
                cnf={"source": picture.path, "as": "file", "width": width, "height": height},
                master=self,
            )
            picture.path.unlink()
        self._canvas.itemconfigure(self._item, image=self._image or "")
