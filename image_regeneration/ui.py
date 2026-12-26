"""The window. Everything it shows comes from a `Session`, which does the work elsewhere."""

import signal
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, font, messagebox, ttk
from typing import Literal

from image_regeneration.config import InputError
from image_regeneration.islands import HistoryPoint
from image_regeneration.session import (
    PREVIEW_GAP,
    Phase,
    Picture,
    Previews,
    Session,
    bends,
    place_labels,
    preview_gap,
    readouts,
    ticks,
)

POLL_MS = 20
GAP = 20  # between groups, in points
SIDEBAR_WIDTH = 260
TITLE_TOP = 4
TITLE_GAP = 8  # between a picture and its title
EXPORT_SIZES = (1024, 2048, 4096)
PREVIEW_HEIGHT = 75
LINE_HEIGHT = 18  # of text on a canvas
STEP_HEIGHT = 26  # of the row with the steps, clear of the percentages below it
RING = 2  # around the best preview
PLOT_HEIGHT = 90
PLOT_INSET = 10  # half a slider knob, so that the chart lines up with the slider
TICK_GAP = 16  # at least, between the numbers below the chart
# The pictures come first: in a lower window, the previews go before the chart does.
PREVIEWS_FROM = 700  # height in points of everything right of the sidebar
CHART_FROM = 580


class Window:
    """Pickers and controls on the left, target and best picture with their progress right."""

    def __init__(self) -> None:
        """Build the window around a new session. Raise InputError if Tk is too old."""
        if tk.TkVersion < 9:
            raise InputError(
                f"The window needs Tk 9, but this Python has Tk {tk.TkVersion}. Use uv run."
            )
        self.session = Session()
        self._listed: list[Path] | None = None  # blocks that the list shows
        self.root = tk.Tk()
        self.root.title("Image Regeneration")
        self.root.geometry("1280x830")
        self.root.minsize(820, 420)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)
        self._add_styles()
        self._add_menus()

        sidebar = ttk.Frame(self.root, padding=GAP, width=SIDEBAR_WIDTH)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)
        self._add_controls(sidebar)
        main = ttk.Frame(self.root, padding=GAP)
        main.grid(row=0, column=1, sticky="nsew")
        self._add_pictures(main)
        self._add_details(main)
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

    def _add_menus(self) -> None:
        """Replace the menus that Tk makes for its own developers."""
        bar = tk.Menu(self.root)
        # Tk adds the usual items, such as Quit and Minimize, to the menus with these two names.
        app = tk.Menu(bar, name="apple")
        app.add_command(label="About Image Regeneration", command=self._show_about)
        bar.add_cascade(menu=app)
        file = tk.Menu(bar, tearoff=False)
        file.add_command(label="Close", accelerator="Command-W", command=self.close)
        bar.add_cascade(label="File", menu=file)
        bar.add_cascade(label="Window", menu=tk.Menu(bar, name="window"))
        self.root.configure(menu=bar)

    def _show_about(self) -> None:
        messagebox.showinfo(
            message="Image Regeneration",
            detail="Rebuilds a picture out of smaller images.",
            parent=self.root,
        )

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

    def _add_details(self, main: ttk.Frame) -> None:
        """Add the history, the islands and the chart, which share their left and right edges."""
        details = ttk.Frame(main)
        details.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(GAP, 0))
        details.columnconfigure(0, minsize=90)
        details.columnconfigure(1, weight=1)
        ttk.Label(details, text="History", style="Heading.TLabel").grid(sticky="w")
        self.slider = ttk.Scale(details, command=self._look_at)
        self.slider.grid(row=0, column=1, sticky="ew")
        self.slider.bind("<Configure>", lambda _: self._refresh())
        # Go where the user clicks, like every slider on a Mac.
        self.slider.bind_class("TScale", "<Button-1>", "ttk::scale::Jump %W %x %y")
        for keys, direction in (("<Left>", "<Down>"), -1), (("<Right>", "<Up>"), 1):
            for key in keys:
                self.slider.bind(key, lambda _, by=direction: self._look_at_neighbor(by))
        self.newest = ttk.Button(details, width=11, command=self._look_at_newest)
        self.newest.grid(row=0, column=2, padx=(12, 0))

        self.islands = ttk.Label(details, style="Heading.TLabel")
        self.islands.grid(row=1, sticky="nw", pady=(GAP, 0))
        self.previews = PreviewRow(details)
        self.previews.grid(row=1, column=1, columnspan=2, sticky="ew", pady=(GAP - RING, 0))
        self.previews.bind("<Configure>", lambda _: self._measure_previews())

        self.axes = ttk.Frame(details)
        self.axes.grid(row=2, sticky="nsw", pady=(GAP + STEP_HEIGHT - LINE_HEIGHT // 2, 0))
        self.axes.rowconfigure(0, weight=1)
        ttk.Label(self.axes, text="Similarity", style="Heading.TLabel").grid(sticky="nw")
        ttk.Label(self.axes, text="Generation").grid(row=1, sticky="w")
        self.chart = Chart(details)
        self.chart.grid(row=2, column=1, columnspan=2, sticky="ew", pady=(GAP, 0))
        main.bind("<Configure>", lambda event: self._make_room(event.height))

    def _add_progress(self, main: ttk.Frame) -> None:
        self.caution = tk.Image(
            "nsimage", cnf={"source": "NSCaution", "width": 16, "height": 16}, master=self.root
        )
        self.message = ttk.Label(main, compound="left")
        self.message.grid(row=2, column=0, columnspan=2, sticky="w", pady=(GAP, 6))
        self.bar = ttk.Progressbar(main)
        self.bar.grid(row=3, column=0, columnspan=2, sticky="ew")
        row = ttk.Frame(main)
        row.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(12, 0))
        self.values: dict[str, ttk.Label] = {}
        # Wide enough for the longest values, so that nothing moves while they change.
        for column, (name, width) in enumerate(
            zip(readouts(None, 0), (80, 260, 95, 80), strict=True)
        ):
            row.columnconfigure(column, weight=1, minsize=width)
            ttk.Label(row, text=name).grid(row=0, column=column, sticky="w")
            # As wide as its column. A width that follows the text would move the pictures by a
            # point now and then, and each time they would have to be drawn again.
            self.values[name] = ttk.Label(row, style="Value.TLabel", width=1)
            self.values[name].grid(row=1, column=column, sticky="ew")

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

    def _look_at(self, generation: str) -> None:
        self.session.look_at(float(generation))
        self._refresh()

    def _look_at_neighbor(self, direction: int) -> str:
        self.session.look_at_neighbor(direction)
        self._refresh()
        return "break"  # instead of one generation, which is less than one moment

    def _look_at_newest(self) -> None:
        self.session.look_at_newest()
        self._refresh()

    def _export(self) -> None:
        """Ask for a place and save the picture that is shown, which can be an earlier one."""
        moment = self.session.moment
        generation = f"-generation-{moment.generation}" if moment else ""
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Export picture",
            message=f"Exports generation {moment.generation:,}, as shown" if moment else "",
            initialfile=f"{self.session.target.stem}-blocks{generation}.png",
            defaultextension=".png",
            filetypes=[("PNG", ".png")],
        )
        if path:
            self.session.export(Path(path), int(self.export_size.get().split()[0]))
            self._refresh()

    def _press_default(self) -> None:
        """Press the blue button, as Return does in every Mac window."""
        for button in (self.start, self.export, self.newest):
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

    def _measure_previews(self) -> None:
        """Tell the session the room for previews, which is none while they are hidden."""
        shown = self.previews.winfo_manager()
        self.session.preview_room = (
            (self.previews.winfo_width() - 2 * RING, PREVIEW_HEIGHT) if shown else (0, 0)
        )
        self._refresh()

    def _make_room(self, height: int) -> None:
        """Hide what does not fit in a low window, so that the pictures stay large."""
        for widgets, least in (
            ((self.islands, self.previews), PREVIEWS_FROM),
            ((self.axes, self.chart), CHART_FROM),
        ):
            for widget in widgets:
                if height >= least:
                    widget.grid()
                else:
                    widget.grid_remove()
        self._measure_previews()

    def _poll(self) -> None:
        self.root.after(POLL_MS, self._poll)  # first, so that no error can end the polling
        if self.session.poll():
            self._refresh()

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
        # The next step is the blue button: Start, then Back to live if needed, then Export.
        self.start.configure(
            default="active" if session.can_start and not session.can_export else "normal"
        )
        self.export.configure(default="active" if session.can_export else "normal")
        self.target.configure(text=session.target.name if session.target else "")
        if self._listed is not session.blocks:
            self._listed = session.blocks
            self.blocks.delete(*self.blocks.get_children())
            for path in session.blocks:
                self.blocks.insert("", "end", text=path.stem)

        if session.phase is Phase.PREPARING:
            hint = "Preparing…"
        else:
            hint = "Press Start to rebuild the target out of the blocks"
        self.target_view.show(session.target_picture, session.picture_size, "")
        if session.moment:
            title = (
                f"Generation {session.moment.generation:,}, {session.moment.similarity:.1%} similar"
            )
        else:
            title = "Finished picture" if session.finished else "Best so far"
        self.best_view.title.configure(text=title)
        self.best_view.show(session.best_picture, session.picture_size, hint)

        self._refresh_details()
        self.message.configure(text=session.message, image=self.caution if session.failed else "")
        if session.phase not in (Phase.LOADING, Phase.PREPARING):
            self.bar.stop()
            self.bar.configure(
                mode="determinate",
                maximum=session.settings.generations,
                value=session.update.generation if session.update else 0,
            )
        elif str(self.bar["mode"]) == "determinate":
            # The moving part goes from one end to the other in `maximum` small steps.
            self.bar.configure(mode="indeterminate", maximum=100)
            self.bar.start()
        for name, value in readouts(session.update, session.settings.generations).items():
            self.values[name].configure(text=value)

    def _refresh_details(self) -> None:
        session = self.session
        has_history = len(session.history) > 1
        last = session.history[-1].generation if has_history else 1
        self.slider.configure(to=last, value=session.moment.generation if session.moment else last)
        self.slider.state(["!disabled" if has_history else "disabled"])
        self.newest.configure(
            text="Back to latest" if session.update and not session.can_stop else "Back to live",
            default="active" if session.moment and session.can_stop else "normal",
        )
        self.newest.state(["!disabled" if session.moment else "disabled"])
        count, islands = session.preview_count, session.settings.islands
        self.islands.configure(
            text=f"Islands\n{count} of {islands}" if 0 < count < islands else "Islands"
        )
        self.previews.show(session.previews, session.preview_size, count)
        self.chart.show(session.history, session.steps, session.moment, self.slider.winfo_width())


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
        self._canvas.grid(sticky="w")  # the title can be wider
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
        self._picture, self._image = picture, picture and open_picture(self, picture)
        self._canvas.itemconfigure(self._item, image=self._image or "")


class PreviewRow(tk.Canvas):
    """Small pictures of the islands, each with its number below."""

    def __init__(self, parent: ttk.Frame) -> None:
        """Show nothing yet."""
        super().__init__(
            parent,
            height=PREVIEW_HEIGHT + 2 * RING + LINE_HEIGHT,
            highlightthickness=0,
            background="systemWindowBackgroundColor",
        )
        self._shown: tuple | None = None
        self._image: tk.Image | None = None

    def show(self, previews: Previews | None, size: tuple[int, int], count: int) -> None:
        """Show the previews, or empty areas for `count` of them."""
        if (previews, size, count) == self._shown:
            return
        if previews and (self._shown is None or previews is not self._shown[0]):
            self._image = open_picture(self, previews.picture)
        self._shown = previews, size, count
        self.delete("all")
        width, height = previews.size if previews else size
        gap = preview_gap(width)
        margin = RING + (gap - PREVIEW_GAP) // 2  # room for a label wider than its picture
        if previews:
            self.create_image(margin, RING, anchor="nw", image=self._image)
        for place, number in enumerate(previews.islands if previews else range(count)):
            left = margin + place * (width + gap)
            is_best = previews is not None and number == previews.best
            if not previews:
                self.create_rectangle(
                    left,
                    RING,
                    left + width,
                    RING + height,
                    width=0,
                    fill="systemWindowBackgroundColor2",
                )
            elif place:
                self.create_rectangle(
                    left - gap,
                    RING,
                    left,
                    RING + height,
                    width=0,
                    fill="systemWindowBackgroundColor",
                )
            self.create_text(
                left + width / 2,
                2 * RING + height,
                anchor="n",
                fill="systemLabelColor",
                text=f"{number + 1}, best" if is_best else number + 1,
            )
        if previews:
            left = margin + previews.islands.index(previews.best) * (width + gap)
            self.create_rectangle(
                left - RING / 2,
                RING / 2,
                left + width + RING / 2,
                RING * 1.5 + height,
                width=RING,
                outline="systemControlAccentColor",
            )


class Chart(tk.Canvas):
    """Similarity over the generations so far, with the steps from low to high resolution."""

    def __init__(self, parent: ttk.Frame) -> None:
        """Show empty axes."""
        super().__init__(
            parent,
            height=STEP_HEIGHT + PLOT_HEIGHT + LINE_HEIGHT + 4,
            highlightthickness=0,
            background="systemWindowBackgroundColor",
        )

    def show(
        self,
        history: tuple[HistoryPoint, ...],
        steps: dict[int, HistoryPoint],
        moment: HistoryPoint | None,
        width: int,
    ) -> None:
        """Draw everything again, `width` points wide without the numbers on the right."""
        self.delete("all")
        left, right = PLOT_INSET, width - PLOT_INSET
        if right <= left:
            return
        top, bottom = STEP_HEIGHT, STEP_HEIGHT + PLOT_HEIGHT
        newest = history[-1].generation if history else 0
        # From the quarter where the run started up to a perfect match.
        lowest = min(3, int(4 * min((point.similarity for point in history), default=0)))

        def x(generation: int) -> float:
            return left + (right - left) * generation / max(1, newest)

        def y(similarity: float) -> float:
            return bottom - PLOT_HEIGHT * (similarity - lowest / 4) / (1 - lowest / 4)

        for quarter in range(lowest, 5):
            height = y(quarter / 4)
            self.create_line(left, height, right, height, fill="systemSeparatorColor")
            self.create_text(
                right + 12, height, anchor="w", fill="systemLabelColor", text=f"{quarter / 4:.0%}"
            )
        text_width = font.nametofont("TkDefaultFont").measure
        room = text_width(f"{newest:,}") + TICK_GAP
        for generation in ticks(newest, max(1, min(6, int((right - left) // room)))):
            label = f"{generation:,}"
            if newest and x(generation) + text_width(label) / 2 < right:  # clear of percentages
                self.create_text(
                    x(generation), bottom + 4, anchor="n", fill="systemLabelColor", text=label
                )
        lines = [x(point.generation) for point in steps.values()]
        labels = [f"Step {step}, {point.size} px" for step, point in steps.items()]
        # The last step is short, so its label may go on above the percentages.
        edge = max(right, self.winfo_width())
        places = place_labels(lines, [text_width(label) for label in labels], edge)
        if None in places:
            labels = [f"Step {step}" for step in steps]
            places = place_labels(lines, [text_width(label) for label in labels], edge)
        for step, line, label, place in zip(steps, lines, labels, places, strict=True):
            if step > 1:
                self.create_line(line, 0, line, bottom, fill="systemSecondaryLabelColor")
            if place is not None:
                self.create_text(place, 0, anchor="nw", fill="systemLabelColor", text=label)
        # Tk rounds to whole points, so without `bends` a slow rise would look like stairs.
        points = bends([(x(point.generation), round(y(point.similarity))) for point in history])
        if len(points) > 1:
            self.create_line(points, width=2, fill="systemControlAccentColor", joinstyle="round")
        if moment:
            place = x(moment.generation)
            self.create_line(place, top, place, bottom, width=2, fill="systemControlAccentColor")
        if history:
            point = moment or history[-1]
            place, height = x(point.generation), y(point.similarity)
            self.create_oval(
                place - 5,
                height - 5,
                place + 5,
                height + 5,
                width=2,
                fill="systemControlAccentColor",
                outline="systemWindowBackgroundColor",
            )


def open_picture(parent: tk.Misc, picture: Picture) -> tk.Image:
    """Return a picture as an image for Tk and remove its file."""
    if picture.path.suffix == ".ppm":
        image = tk.PhotoImage(master=parent, file=picture.path)
    else:
        # Unlike a PhotoImage, this shows every pixel of a Retina screen.
        width, height = picture.size
        image = tk.Image(
            "nsimage",
            cnf={"source": picture.path, "as": "file", "width": width, "height": height},
            master=parent,
        )
    picture.path.unlink(missing_ok=True)
    return image
