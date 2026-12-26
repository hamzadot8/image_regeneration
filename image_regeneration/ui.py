"""The window. Everything it shows comes from a `Session`, which does the work elsewhere."""

import signal
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import filedialog, font, messagebox, ttk
from typing import Literal, NamedTuple

from image_regeneration.config import LABELS, InputError
from image_regeneration.islands import HistoryPoint
from image_regeneration.session import (
    PREVIEW_GAP,
    THUMBNAIL,
    Block,
    Phase,
    Picture,
    Previews,
    Session,
    bends,
    clock,
    place_labels,
    preview_gap,
    readouts,
    ticks,
)

POLL_MS = 20
GAP = 20  # between groups, in points
SIDEBAR_WIDTH = 320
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
SCROLLBAR_WIDTH = 16
ROW_HEIGHT = THUMBNAIL + 14  # of a block in the list


class Entry(NamedTuple):
    """How a number among the settings is presented, below its name in LABELS."""

    name: str  # in Settings
    explanation: str
    unit: str = ""


SETTINGS = {
    "Length and detail": (
        Entry("generations", "Rounds of evolving. A longer run gives a better picture."),
        Entry(
            "block_count",
            "How many blocks make up the picture. A higher count shows finer details but takes "
            "longer.",
        ),
        Entry(
            "resolution",
            "Longest side while evolving. A higher value shows finer details but takes longer.",
            "px",
        ),
        Entry(
            "min_block_px",
            "In pixels of the current step. The first steps are smaller, so there it covers "
            "more of the picture.",
            "px",
        ),
        Entry("max_block_fraction", "Compared with the longest side of the picture.", "%"),
    ),
    "Evolution": (
        Entry("islands", "Groups of pictures that evolve apart from each other."),
        Entry(
            "population",
            "Pictures in each group. A larger group tries out more, but every round takes "
            "longer.",
        ),
        Entry(
            "migration_interval",
            "Generations after which each island passes its best picture on.",
        ),
        Entry("mutated_genes", "Blocks that change in each new picture."),
        Entry("seed", "The same seed and settings give the same picture again."),
    ),
}


class Window:
    """Images, settings and controls on the left, both pictures and their progress right."""

    def __init__(self) -> None:
        """Build the window around a new session. Raise InputError if Tk is too old."""
        if tk.TkVersion < 9:
            raise InputError(
                f"The window needs Tk 9, but this Python has Tk {tk.TkVersion}. Use uv run."
            )
        self.session = Session()
        self.root = tk.Tk()
        self.root.title("Image Regeneration")
        self.root.geometry("1280x830")
        self.root.minsize(880, 520)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)
        self._add_styles()
        self._add_menus()
        self.caution = tk.Image(
            "nsimage", cnf={"source": "NSCaution", "width": 16, "height": 16}, master=self.root
        )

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
        style.configure("TNotebook", padding=0)  # in line with everything else on the left
        # Without the usual border, which would be a lot of boxes in a list.
        style.layout("Remove.TButton", [("Button.label", {"sticky": "nsew"})])
        style.configure("Remove.TButton", padding=7)
        style.map(
            "Remove.TButton",
            foreground=[
                ("disabled", "systemTertiaryLabelColor"),
                ("active", "systemLabelColor"),
                ("", "systemSecondaryLabelColor"),
            ],
        )
        style.configure(
            "Small.TLabel",
            font="systemSmallSystemFont",
            foreground="systemSecondaryLabelColor",
        )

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
        """Add the images and settings, and below them what stays visible at any height."""
        # Resume last run needs more than half.
        sidebar.columnconfigure(0, weight=1)
        sidebar.columnconfigure(1, minsize=SIDEBAR_WIDTH // 2 - GAP + 12)
        sidebar.rowconfigure(2, weight=1)
        ttk.Label(sidebar, text="Target", style="Heading.TLabel").grid(sticky="w")
        self.choose_target = ttk.Button(sidebar, text="Choose…", command=self._choose_target)
        self.choose_target.grid(row=0, column=1, sticky="e")
        self.target = ttk.Label(sidebar)
        self.target.grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 12))

        self.tabs = ttk.Notebook(sidebar)
        self.tabs.grid(row=2, column=0, columnspan=2, sticky="nsew")
        self.blocks = BlocksTab(self.tabs, self.session, self._add_blocks, self._refresh)
        self.tabs.add(self.blocks, text="Blocks")
        self.settings = SettingsTab(self.tabs, self.session, self.caution, self._refresh)
        self.tabs.add(self.settings, text="Settings")

        self.notice = ttk.Label(
            sidebar, compound="left", wraplength=SIDEBAR_WIDTH - 2 * GAP - 28
        )
        self.notice.grid(row=3, column=0, columnspan=2, sticky="w", pady=(12, 0))
        self.last_run = ttk.Label(sidebar)
        self.last_run.grid(row=4, column=0, columnspan=2, sticky="w")
        # The first button starts, pauses and resumes. The second one stops, or picks up the
        # last run, so that only what can be done next is there.
        self.start = ttk.Button(sidebar, command=self._start)
        self.start.grid(row=5, column=0, sticky="ew", padx=(0, 6), pady=(8, 12))
        self.stop = ttk.Button(sidebar, command=self._stop)
        self.stop.grid(row=5, column=1, sticky="ew", padx=(6, 0), pady=(8, 12))
        self.export_size = tk.StringVar(self.root, f"{EXPORT_SIZES[1]} px")
        self.sizes = ttk.OptionMenu(
            sidebar, self.export_size, self.export_size.get(), *(f"{n} px" for n in EXPORT_SIZES)
        )
        self.sizes.grid(row=6, column=0, sticky="ew", padx=(0, 6))
        self.export = ttk.Button(
            sidebar, text="Export PNG…", command=lambda: self._export("PNG")
        )
        self.export.grid(row=6, column=1, sticky="ew", padx=(6, 0))
        self.svg_note = ttk.Label(sidebar, style="Small.TLabel")
        self.svg_note.grid(row=7, column=0, sticky="w", pady=(8, 0))
        self.export_svg = ttk.Button(
            sidebar, text="Export SVG…", command=lambda: self._export("SVG")
        )
        self.export_svg.grid(row=7, column=1, sticky="ew", padx=(6, 0), pady=(8, 0))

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

    def _add_blocks(self) -> None:
        paths = filedialog.askopenfilenames(
            parent=self.root, title="Add one or more blocks", filetypes=[("Blocks", ".png .svg")]
        )
        if paths:
            self.session.add_blocks([Path(path) for path in paths])
            self._refresh()

    def _start(self) -> None:
        """Do what the first button says: start, pause or resume."""
        session = self.session
        if session.can_pause:
            session.pause()
        elif session.can_resume:
            session.resume()
        elif session.can_start and (not session.loses_long_run or self._confirm_start()):
            session.start()
        self._refresh()

    def _confirm_start(self) -> bool:
        saved = self.session.saved
        return messagebox.askokcancel(
            message="Replace the last run?",
            detail=f"Only one run is kept. The last one, {saved.target}, evolved for "
            f"{clock(saved.elapsed)}. After a new run starts, it cannot be opened, resumed or "
            "exported anymore.",
            icon="warning",
            default="cancel",
            parent=self.root,
        )

    def _confirm_opening(self) -> bool:
        return messagebox.askokcancel(
            message=f"{self.stop['text']}?",
            detail="It comes with its own images and settings. They replace what you have "
            "changed in this window.",
            icon="warning",
            default="cancel",
            parent=self.root,
        )

    def _stop(self) -> None:
        """Do what the second button says: stop, or pick up the last run."""
        if self.session.can_resume_last:
            if not self.session.loses_changes or self._confirm_opening():
                self.session.resume_last()
        else:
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

    def _export(self, file_type: Literal["PNG", "SVG"]) -> None:
        """Ask for a place and save the picture that is shown, which can be an earlier one."""
        moment = self.session.moment
        generation = f"-generation-{moment.generation}" if moment else ""
        extension = f".{file_type.lower()}"
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Export picture",
            message=f"Exports generation {moment.generation:,}, as shown" if moment else "",
            initialfile=f"{self.session.target.stem}-blocks{generation}{extension}",
            defaultextension=extension,
            filetypes=[(file_type, extension)],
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
            (self.choose_target, session.can_edit),
            (self.start, session.can_start or session.can_pause or session.can_resume),
            (self.stop, session.can_stop or session.can_resume_last),
            (self.sizes, session.can_export),
            (self.export, session.can_export),
            (self.export_svg, session.can_export_svg),
        ):
            widget.state(["!disabled" if enabled else "disabled"])
        # The next step is the blue button: Start or Resume, then Back to live if needed, then
        # Export, or Start again after a change.
        starts = session.can_start and (not session.can_export or session.is_previous)
        if session.can_resume:
            label = "Resume"
        elif session.phase in (Phase.READY, Phase.LOADING, Phase.SAVING):
            label = "Start"
        else:
            label = "Pause"
        self.start.configure(
            text=label,
            default="active" if starts or session.can_resume and not session.moment else "normal",
        )
        self.export.configure(
            default="active" if session.can_export and not starts else "normal"
        )
        self.target.configure(
            text=shorten(session.target.name, SIDEBAR_WIDTH - 2 * GAP) if session.target else ""
        )
        if session.can_resume_last:
            saved = session.saved
            done = saved.generation == saved.generations
            self.stop.configure(text="Open last run" if done else "Resume last run")
            progress = (
                "finished" if done else f"{100 * saved.generation // saved.generations}% done"
            )
            room = SIDEBAR_WIDTH - 2 * GAP - 140
            self.last_run.configure(text=f"Last run: {shorten(saved.target, room)}, {progress}")
            self.last_run.grid()
        else:
            self.stop.configure(text="Stop")
            self.last_run.grid_remove()
        self.notice.configure(text=session.notice, image=self.caution if session.is_warning else "")
        self.svg_note.configure(
            # Two lines each, so that nothing moves.
            text=f"Needs SVG blocks,\nnot {shorten(session.not_svg, SIDEBAR_WIDTH // 2 - 60)}"
            if session.not_svg
            else "Stays sharp at\nany size"
        )
        self.blocks.show()
        self.settings.show()

        if session.phase is Phase.PREPARING:
            hint = "Preparing…"
        elif session.can_start:
            hint = "Press Start to rebuild the target out of the blocks"
        else:
            hint = ""
        self.target_view.show(session.target_picture, session.picture_size, "")
        if session.moment:
            title = (
                f"Generation {session.moment.generation:,}, {session.moment.similarity:.1%} similar"
            )
        elif session.is_previous:
            title = "Previous run"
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
                maximum=session.run_settings.generations,
                value=session.update.generation if session.update else 0,
            )
        elif str(self.bar["mode"]) == "determinate":
            # The moving part goes from one end to the other in `maximum` small steps.
            self.bar.configure(mode="indeterminate", maximum=100)
            self.bar.start()
        for name, value in readouts(session.update, session.run_settings.generations).items():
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
        count, islands = session.preview_count, session.run_settings.islands
        self.islands.configure(
            text=f"Islands\n{count} of {islands}" if 0 < count < islands else "Islands"
        )
        self.previews.show(session.previews, session.preview_size, count)
        self.chart.show(session.history, session.steps, session.moment, self.slider.winfo_width())


class ScrollArea(ttk.Frame):
    """Content that moves up and down when it is taller than its room."""

    def __init__(self, parent: ttk.Frame) -> None:
        """Show an empty area. A subclass fills `view` and places what is in it."""
        super().__init__(parent)
        self.columnconfigure(0, weight=1)
        self.columnconfigure(1, minsize=SCROLLBAR_WIDTH)  # so that nothing moves with it
        self.rowconfigure(0, weight=1)
        self.view = ttk.Frame(self)
        self.view.grid(sticky="nsew")
        self.view.bind("<Configure>", lambda _: self.scroll_to(self.offset))
        self._scrollbar = ttk.Scrollbar(self, command=self._drag)
        self.offset = 0

    def content_height(self) -> int:
        """Return the height of everything in the view."""
        raise NotImplementedError

    def place_content(self) -> None:
        """Move the content up by `offset`."""
        raise NotImplementedError

    def scroll_to(self, offset: float) -> None:
        """Move so that `offset` points of the content are above the view, if possible."""
        height, room = max(1, self.content_height()), self.view.winfo_height()
        self.offset = round(max(0, min(offset, height - room)))
        self._scrollbar.set(self.offset / height, (self.offset + room) / height)
        if height > room:
            self._scrollbar.grid(row=0, column=1, sticky="nse")
        else:
            self._scrollbar.grid_remove()
        self.place_content()

    def reveal(self, top: int, bottom: int) -> None:
        """Scroll as little as needed to show a part of the content."""
        self.scroll_to(max(bottom - self.view.winfo_height(), min(self.offset, top)))

    def follow_wheel(self, widget: tk.Misc) -> None:
        """Scroll when the pointer is over a widget or anything in it."""
        widget.bind("<MouseWheel>", lambda event: self.scroll_to(self.offset - event.delta / 3))
        # The low half holds the vertical distance in points, as a signed number.
        widget.bind(
            "<TouchpadScroll>",
            lambda event: self.scroll_to(
                self.offset - ((event.delta & 0xFFFF ^ 0x8000) - 0x8000)
            ),
        )
        for child in widget.winfo_children():
            self.follow_wheel(child)

    def _drag(self, action: str, amount: str, unit: str = "") -> None:
        if action == "moveto":
            self.scroll_to(float(amount) * self.content_height())
        else:
            step = ROW_HEIGHT if unit == "units" else self.view.winfo_height() - ROW_HEIGHT
            self.scroll_to(self.offset + int(amount) * step)


class BlocksTab(ttk.Frame):
    """The blocks, with buttons and a switch for all of them."""

    def __init__(
        self,
        parent: ttk.Notebook,
        session: Session,
        add: Callable[[], None],
        refresh: Callable[[], None],
    ) -> None:
        """Show an empty list."""
        super().__init__(parent, padding=(0, 4, 0, 0))
        self._session = session
        self._refresh = refresh
        self.columnconfigure((0, 1), weight=1, uniform="half")
        self.rowconfigure(3, weight=1)
        self.add = ttk.Button(self, text="Add…", command=add)
        self.add.grid(sticky="ew", padx=(4, 6))
        self.remove_all = ttk.Button(self, text="Remove all", command=self._remove_all)
        self.remove_all.grid(row=0, column=1, sticky="ew", padx=(6, 4))
        self.recoloring = ttk.Checkbutton(self, command=self._switch)
        self.recoloring.grid(row=1, column=0, columnspan=2, sticky="w", padx=4, pady=8)
        self.caption = ttk.Label(
            self, text="Left: original. Right: what gets recolored.", style="Small.TLabel"
        )
        self.caption.grid(row=2, column=0, columnspan=2, sticky="w", padx=4, pady=(0, 4))
        self.list = BlockList(self, session, refresh)
        self.list.grid(row=3, column=0, columnspan=2, sticky="nsew")

    def show(self) -> None:
        """Show the blocks of the session and what can be done with them."""
        session = self._session
        count = len(session.blocks)
        blocks = f"{count} blocks" if count > 1 else "blocks"
        self.recoloring.configure(text=f"Allow recoloring of all {blocks}")
        self.add.state(["!disabled" if session.can_edit else "disabled"])
        enabled = "!disabled" if session.can_edit and count else "disabled"
        self.remove_all.state([enabled])
        set_switch(self.recoloring, session.recoloring if count else False, enabled)
        self.list.show()

    def _remove_all(self) -> None:
        self._session.remove_all_blocks()
        self._refresh()

    def _switch(self) -> None:
        self._session.allow_recoloring(self._session.recoloring is not True)
        self._refresh()


class BlockList(ScrollArea):
    """A row for each block. Only the rows in view exist, so that any number stays quick.

    It works with the keyboard like a list in any Mac app: the arrow keys go through the rows,
    Space switches recoloring and Delete removes the block.
    """

    def __init__(
        self, parent: ttk.Frame, session: Session, refresh: Callable[[], None]
    ) -> None:
        """Show no rows yet."""
        super().__init__(parent)
        self._session = session
        self._refresh = refresh
        self._shown: tuple[tuple[Block, ...], bool] | None = None
        self._rows: list[BlockRow] = []
        self._images: dict[Path, tk.Image] = {}
        self._current = 0  # row that the keyboard works on
        self._ring = [tk.Frame(self.view, background="systemControlAccentColor") for _ in range(4)]
        self._hint = ttk.Label(
            self.view,
            text="Add the images that the\npicture will be made of.",
            justify="center",
            foreground="systemSecondaryLabelColor",
        )
        self.view.configure(takefocus=True)
        for key, step in (
            ("<Up>", -1),
            ("<Down>", 1),
            ("<Prior>", -5),
            ("<Next>", 5),
            ("<Home>", -(10**6)),
            ("<End>", 10**6),
        ):
            self.view.bind(key, lambda _, step=step: self._go_to(self._current + step))
        self.view.bind("<space>", lambda _: self._switch(self._current))
        self.view.bind("<BackSpace>", lambda _: self._remove(self._current))
        self.view.bind("<Delete>", lambda _: self._remove(self._current))
        self.view.bind("<FocusIn>", lambda _: self._go_to(self._current))
        self.view.bind("<FocusOut>", lambda _: self.place_content())
        self.follow_wheel(self.view)

    def show(self) -> None:
        """Show the blocks of the session if they changed."""
        shown = self._session.blocks, self._session.can_edit
        if self._shown and shown[0] is self._shown[0] and shown[1] == self._shown[1]:
            return
        self._shown = shown
        self._current = max(0, min(self._current, len(shown[0]) - 1))
        if shown[0]:
            self._hint.place_forget()
        else:
            self._hint.place(relx=0.5, rely=0.4, anchor="center")
        files = {
            picture.path
            for block in shown[0]
            for picture in (block.original, block.grey, block.unused)
        }
        self._images = {path: image for path, image in self._images.items() if path in files}
        self.scroll_to(self.offset)

    def content_height(self) -> int:
        """Return the height of all rows, also of those that do not exist."""
        return ROW_HEIGHT * len(self._session.blocks)

    def place_content(self) -> None:
        """Reuse the rows for the blocks in view."""
        blocks = self._session.blocks
        while (len(self._rows) - 1) * ROW_HEIGHT < self.view.winfo_height():
            self._rows.append(BlockRow(self.view, self._switch, self._remove, self._go_to))
            self.follow_wheel(self._rows[-1])
        first = self.offset // ROW_HEIGHT
        for number in range(first, first + len(self._rows)):
            row = self._rows[number % len(self._rows)]
            if number < len(blocks):
                block = blocks[number]
                pictures = block.original, block.grey if block.recolorable else block.unused
                row.show(
                    number,
                    block,
                    [self._image(picture) for picture in pictures],
                    self._session.can_edit,
                )
                row.place(y=number * ROW_HEIGHT - self.offset, relwidth=1, height=ROW_HEIGHT)
            else:
                row.place_forget()
        has_ring = bool(blocks) and self.view.focus_get() is self.view
        top = self._current * ROW_HEIGHT - self.offset
        for side, place in zip(
            self._ring,
            (
                {"y": top, "relwidth": 1, "height": RING},
                {"y": top + ROW_HEIGHT - RING, "relwidth": 1, "height": RING},
                {"y": top, "width": RING, "height": ROW_HEIGHT},
                {"y": top, "relx": 1, "x": -RING, "width": RING, "height": ROW_HEIGHT},
            ),
        ):
            if has_ring:
                side.place(**place)
                side.lift()
            else:
                side.place_forget()

    def _image(self, picture: Picture) -> tk.Image:
        if picture.path not in self._images:
            self._images[picture.path] = open_picture(self, picture)
        return self._images[picture.path]

    def _go_to(self, number: int) -> str:
        """Make a row the current one and show all of it."""
        self._current = max(0, min(number, len(self._session.blocks) - 1))
        self.reveal(self._current * ROW_HEIGHT, (self._current + 1) * ROW_HEIGHT)
        return "break"

    def _switch(self, number: int) -> None:
        if number < len(self._session.blocks):
            self._session.allow_recoloring(
                not self._session.blocks[number].recolorable, number
            )
            self._refresh()

    def _remove(self, number: int) -> None:
        self._session.remove_block(number)
        self._refresh()


class BlockRow(ttk.Frame):
    """A block: its original, what gets recolored, its name, its switch and a remove button."""

    def __init__(
        self,
        parent: ttk.Frame,
        switch: Callable[[int], None],
        remove: Callable[[int], None],
        select: Callable[[int], None],
    ) -> None:
        """Take what to do with the number of the row's block when it is used."""
        super().__init__(parent)
        self._number = 0
        self._shown: tuple[Block, bool] | None = None
        self._name_width = 0
        self.columnconfigure(2, weight=1)
        self.rowconfigure((0, 1), weight=1)
        self._pictures = ttk.Label(self), ttk.Label(self)
        for column, picture in enumerate(self._pictures):
            picture.grid(row=0, column=column, rowspan=2, padx=(4, 0))
        self._name = ttk.Label(self, width=1)
        self._name.grid(row=0, column=2, sticky="sew", padx=(8, 0))
        self._name.bind("<Configure>", self._fit_name)
        # Tab goes to the whole list, not through hundreds of these.
        self._recoloring = ttk.Checkbutton(
            self, text="Allow recoloring", takefocus=False, command=lambda: switch(self._number)
        )
        self._recoloring.grid(row=1, column=2, sticky="nw", padx=(8, 0))
        self._remove = ttk.Button(
            self,
            text="✕",
            style="Remove.TButton",
            takefocus=False,
            command=lambda: remove(self._number),
        )
        self._remove.grid(row=0, column=3, rowspan=2, sticky="ns", padx=(0, 2 * RING), pady=RING)

        def click(_: tk.Event) -> None:
            parent.focus_set()
            select(self._number)

        for widget in (self, *self._pictures, self._name):
            widget.bind("<Button-1>", click)

    def show(
        self, number: int, block: Block, images: list[tk.Image], enabled: bool
    ) -> None:
        """Show a block."""
        self._number = number
        if self._shown and (block, enabled) == self._shown:
            return
        self._shown = block, enabled
        for picture, image in zip(self._pictures, images):
            picture.configure(image=image)
        self._name.configure(text=shorten(block.path.stem, self._name_width))
        state = "!disabled" if enabled else "disabled"
        set_switch(self._recoloring, block.recolorable, state)
        self._remove.state([state])

    def _fit_name(self, event: tk.Event) -> None:
        self._name_width = event.width
        if self._shown:
            self._name.configure(text=shorten(self._shown[0].path.stem, event.width))


class SettingsTab(ttk.Frame):
    """Every setting with an explanation, or with what is wrong with it."""

    def __init__(
        self,
        parent: ttk.Notebook,
        session: Session,
        caution: tk.Image,
        refresh: Callable[[], None],
    ) -> None:
        """Build the form."""
        super().__init__(parent, padding=(0, 4, 0, 0))
        self._session = session
        self._caution = caution
        self._refresh = refresh
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self._changed = ttk.Label(self)
        self._changed.grid(sticky="w", padx=4, pady=(0, 8))
        self.restore = ttk.Button(self, text="Restore defaults", command=self._restore)
        self.restore.grid(row=0, column=1, padx=(0, 4), pady=(0, 8))
        self.form = SettingsForm(self)
        self.form.grid(row=1, column=0, columnspan=2, sticky="nsew")

        content = self.form.content
        self.texts: dict[str, tk.StringVar] = {}
        self.entries: dict[str, ttk.Entry] = {}
        self._explanations: dict[str, ttk.Label] = {}
        self._rows: dict[tk.Misc, ttk.Label] = {}  # what can have the keyboard, and its last line
        self._width = SIDEBAR_WIDTH - 2 * GAP - SCROLLBAR_WIDTH - 36
        for title, entries in SETTINGS.items():
            ttk.Label(content, text=title, style="Heading.TLabel").grid(
                columnspan=3, sticky="w", pady=(12 if self.entries else 0, 8)
            )
            for name, _, unit in entries:
                row = content.grid_size()[1]
                ttk.Label(content, text=LABELS[name]).grid(row=row, sticky="w")
                self.texts[name] = text = tk.StringVar(self)
                text.trace_add("write", lambda *_, name=name: self._change(name))
                self.entries[name] = entry = ttk.Entry(
                    content, textvariable=text, width=8, justify="right"
                )
                entry.grid(row=row, column=1)
                # Leaves the field first, because a new number should not start a run at once.
                entry.bind("<Return>", self._leave)
                entry.bind("<FocusOut>", lambda _, name=name: self._tidy(name))
                ttk.Label(content, text=unit, width=2).grid(row=row, column=2, padx=(4, 0))
                self._explanations[name] = explanation = ttk.Label(
                    content, style="Small.TLabel", compound="left"
                )
                explanation.grid(columnspan=3, sticky="w", pady=(2, 12))
                self._rows[entry] = explanation
            if title == "Length and detail":
                self.colors = ttk.Checkbutton(
                    content, text=LABELS["colors_from_target"], command=self._switch
                )
                self.colors.grid(columnspan=3, sticky="w")
                self._colors_explanation = ttk.Label(
                    content, style="Small.TLabel", wraplength=self._width
                )
                self._colors_explanation.grid(columnspan=3, sticky="w", pady=(2, 12))
                self._rows[self.colors] = self._colors_explanation
        self.form.follow_wheel(self.form.view)
        for widget in self._rows:
            widget.bind("<FocusIn>", lambda _: self._reveal_focused())
        # A warning takes room from the form, maybe where someone is typing.
        self.form.view.bind("<Configure>", lambda _: self._reveal_focused(), add=True)

    def show(self) -> None:
        """Show the settings of the session."""
        session = self._session
        state = "!disabled" if session.can_edit else "disabled"
        changed = session.changed_settings
        self._changed.configure(text=f"{changed} changed" if changed else "All defaults")
        self.restore.state([state if changed else "disabled"])
        for entries in SETTINGS.values():
            for name, explanation, _ in entries:
                if self.texts[name].get() != session.entries[name]:
                    self.texts[name].set(session.entries[name])
                problem = session.problems.get(name)
                if name == "resolution":
                    explanation = session.resolution_note or explanation
                self.entries[name].state([state, "invalid" if problem else "!invalid"])
                self._explanations[name].configure(
                    text=problem or explanation,
                    image=self._caution if problem else "",
                    wraplength=self._width - (20 if problem else 0),
                    foreground="systemLabelColor" if problem else "systemSecondaryLabelColor",
                )
        can_recolor = session.recoloring is not False
        set_switch(
            self.colors, session.colors_from_target, state if can_recolor else "disabled"
        )
        self._colors_explanation.configure(
            text="New blocks take the target’s color at their place. When off, their colors "
            "are completely random."
            if can_recolor
            else "Has no effect now, because no block may be recolored."
        )

    def _change(self, name: str) -> None:
        if self.texts[name].get() != self._session.entries[name]:
            self._session.set_entry(name, self.texts[name].get())
            self._refresh()

    def _tidy(self, name: str) -> None:
        self._session.tidy_entry(name)
        self._refresh()

    def _switch(self) -> None:
        self._session.start_with_target_colors(not self._session.colors_from_target)
        self._refresh()

    def _restore(self) -> None:
        self._session.restore_defaults()
        self._refresh()

    def _leave(self, _: tk.Event) -> str:
        self.winfo_toplevel().focus_set()
        return "break"

    def _reveal_focused(self) -> None:
        """Scroll to the setting that has the keyboard."""
        widget = self.focus_get()
        if widget in self._rows:
            last = self._rows[widget]
            self.form.reveal(widget.winfo_y() - GAP, last.winfo_y() + last.winfo_height())


class SettingsForm(ScrollArea):
    """The part of the settings that scrolls."""

    def __init__(self, parent: ttk.Frame) -> None:
        """Show an empty form."""
        super().__init__(parent)
        self.content = ttk.Frame(self.view, padding=(4, 0))
        self.content.columnconfigure(0, weight=1)
        self.content.bind("<Configure>", lambda _: self.scroll_to(self.offset))

    def content_height(self) -> int:
        """Return the height that all settings need."""
        return self.content.winfo_reqheight()

    def place_content(self) -> None:
        """Move all settings."""
        self.content.place(y=-self.offset, relwidth=1)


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


def set_switch(switch: ttk.Checkbutton, value: bool | None, state: str) -> None:
    """Show a checkbox as on, off or, for None, mixed."""
    switch.state(
        [
            state,
            "selected" if value else "!selected",
            "alternate" if value is None else "!alternate",
        ]
    )


def shorten(text: str, width: int) -> str:
    """Leave out the middle of a text that is too wide, because names often differ at the end."""
    measure = font.nametofont("TkDefaultFont").measure
    width -= 4  # a label needs a little more than its text
    if measure(text) <= width:
        return text
    for kept in range(len(text) - 1, 1, -1):
        shorter = f"{text[: (kept + 1) // 2]}…{text[-(kept // 2) :]}"
        if measure(shorter) <= width:
            return shorter
    return "…"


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
