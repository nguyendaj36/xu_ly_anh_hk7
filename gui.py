import csv
import json
import os
import tkinter as tk
from pathlib import Path
from queue import Empty, SimpleQueue
from tempfile import mkdtemp
from threading import Thread
from time import monotonic
from tkinter import filedialog, messagebox, ttk

import cv2
import torch
from PIL import Image, ImageTk

from alpr.counting import UNIQUE_FIELDS
from alpr.data import ROOT
from alpr.pipeline import DEFAULT_CONFIDENCE, Recognizer
from alpr.review import DECISION_FIELDS, review_decision, reviewed_plates
from alpr.verifier import context_crop
from alpr.video import DEFAULT_MIN_HITS
from main import run_images, run_video, save_csv


MODES = ('Ảnh', 'Thư mục ảnh', 'Video')
RESULT_LIMIT = 1500
IMAGE_COLUMNS = (('image', 'Ảnh', 230), ('plate', 'Biển số', 105), ('confidence', 'Điểm OCR', 86),
                 ('status', 'Trạng thái', 174))
EVENT_COLUMNS = (('track_id', 'Lượt', 65), ('plate', 'Biển số', 125), ('start_s', 'Bắt đầu (s)', 110),
                 ('end_s', 'Kết thúc (s)', 110), ('matching_reads', 'Lần đọc khớp', 120))
UNIQUE_COLUMNS = (('plate', 'Biển số', 125), ('appearances', 'Số lượt', 80), ('start_s', 'Đầu tiên (s)', 110),
                  ('end_s', 'Cuối cùng (s)', 110), ('track_ids', 'Mã các lượt', 140))
REVIEW_COLUMNS = (('track_id', 'Lượt', 65), ('start_s', 'Bắt đầu (s)', 100), ('end_s', 'Kết thúc (s)', 100),
                  ('matching_reads', 'Lần đọc khớp', 115), ('reason', 'Lý do cần xem lại', 225))
STATUSES = {'recognized': 'Qua kiểm tra tự động', 'no_plate': 'Không phát hiện biển số',
            'needs_review': 'Cần xem lại', 'no_read': 'Không xác nhận được', 'read_error': 'Lỗi đọc ảnh'}
REASONS = {'insufficient_reads': 'Chưa đủ lần đọc khớp', 'short_span': 'Khoảng quan sát quá ngắn',
           'conflicting_reads': 'Các lần đọc mâu thuẫn', 'insufficient_support': 'Chưa đủ khung ủng hộ',
           'conflicting_tracks': 'Hai lượt liền nhau có chuỗi gần giống', 'weak_characters': 'Ký tự chưa đủ rõ để tính',
           'second_ocr_missing': 'OCR thứ hai chưa xác nhận biển hai dòng'}


def table_rows(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as source:
        return [row for _, row in zip(range(RESULT_LIMIT), csv.DictReader(source))]


class App:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.messages = SimpleQueue()
        self.busy = False
        self.result = None
        self.review_source = None
        self.review_rows = {}
        self.decisions = {}
        self.audited = tk.StringVar(value='')
        self.preview_image = None
        self.mode = tk.StringVar(value=MODES[0])
        self.source = tk.StringVar()
        self.destination = tk.StringVar(value=str(ROOT / 'outputs' / 'gui'))
        self.status = tk.StringVar(value='Chọn một ảnh, thư mục ảnh hoặc video để bắt đầu.')
        self.summary = tk.StringVar(value='Kết quả sẽ xuất hiện sau khi nhận dạng.')
        self.advanced = tk.StringVar(value='3')

        root.title('Nhận dạng biển số xe')
        root.geometry('1080x720')
        root.minsize(850, 590)
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('.', font=('Segoe UI', 10))
        style.configure('TFrame', background='#f0f4f8')
        style.configure('TLabel', background='#f0f4f8', foreground='#16263b')
        style.configure('Title.TLabel', font=('Segoe UI', 25, 'bold'), foreground='#112947')
        style.configure('Summary.TLabel', font=('Segoe UI', 12, 'bold'))
        style.configure('Primary.TButton', background='#174e8a', foreground='white', padding=(16, 7))
        style.map('Primary.TButton', background=[('active', '#103b6b'), ('disabled', '#748499')])
        style.configure('Treeview', rowheight=27)
        style.configure('Treeview.Heading', font=('Segoe UI', 10, 'bold'))

        body = ttk.Frame(root, padding=22)
        body.grid(sticky='nsew')
        body.columnconfigure(1, weight=1)
        body.rowconfigure(8, weight=1)
        ttk.Label(body, text='Nhận dạng biển số xe', style='Title.TLabel').grid(row=0, columnspan=4, sticky='w', pady=(0, 13))
        ttk.Label(body, text='Đầu vào').grid(row=1, column=0, sticky='w')
        self.mode_box = ttk.Combobox(body, values=MODES, textvariable=self.mode, state='readonly', width=17)
        self.mode_box.grid(row=1, column=1, sticky='w', pady=4)
        self.mode_box.bind('<<ComboboxSelected>>', self.change_mode)
        self.video_options = ttk.Frame(body)
        self.video_options.grid(row=1, column=2, columnspan=2, sticky='e', padx=(8, 0))
        ttk.Label(self.video_options, text='Đọc mỗi').pack(side='left', padx=(0, 5))
        self.stride = ttk.Spinbox(self.video_options, textvariable=self.advanced, from_=1, to=30, width=4)
        self.stride.pack(side='left')
        ttk.Label(self.video_options, text='khung').pack(side='left', padx=(5, 0))
        self.video_options.grid_remove()

        self.source_entry, self.source_button = self.path_row(body, 2, 'Đường dẫn', self.source, self.choose_source)
        self.dest_entry, self.dest_button = self.path_row(body, 3, 'Nơi lưu', self.destination, self.choose_destination)
        self.start_button = ttk.Button(body, text='Bắt đầu', style='Primary.TButton', command=self.start)
        self.start_button.grid(row=4, column=0, sticky='w', pady=(11, 7))
        self.bar = ttk.Progressbar(body, maximum=100, mode='determinate')
        self.bar.grid(row=4, column=1, columnspan=3, sticky='ew', padx=(12, 0))
        ttk.Label(body, textvariable=self.status).grid(row=5, columnspan=4, sticky='w', pady=(0, 7))
        ttk.Separator(body).grid(row=6, columnspan=4, sticky='ew', pady=(2, 10))
        ttk.Label(body, textvariable=self.summary, style='Summary.TLabel').grid(row=7, columnspan=4, sticky='w', pady=(0, 9))

        self.results = ttk.Panedwindow(body, orient='horizontal')
        self.results.grid(row=8, columnspan=4, sticky='nsew')
        self.tabs = ttk.Notebook(self.results)
        self.results.add(self.tabs, weight=3)
        self.views = {}
        self.preview = ttk.Frame(self.results, padding=(10, 2))
        self.image_label = ttk.Label(self.preview, anchor='center', text='Chọn một dòng để xem ảnh.')
        self.image_label.pack(fill='both', expand=True)
        self.preview.bind('<Configure>', self.resize_preview)
        self.set_tables(False)

        buttons = ttk.Frame(body)
        buttons.grid(row=9, columnspan=4, sticky='ew', pady=(12, 0))
        self.open_dir = ttk.Button(buttons, text='Mở thư mục kết quả', command=self.open_output, state='disabled')
        self.open_dir.pack(side='left')
        self.open_video = ttk.Button(buttons, text='Mở video kết quả', command=self.play_video, state='disabled')
        self.open_video.pack(side='left', padx=(9, 0))
        self.review_button = ttk.Button(buttons, text='Đối chiếu lượt', command=self.open_review, state='disabled')
        self.review_button.pack(side='left')
        ttk.Label(buttons, textvariable=self.audited).pack(side='right')

    def path_row(self, parent, row, label, variable, command):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky='w', padx=(0, 12))
        entry = ttk.Entry(parent, textvariable=variable)
        entry.grid(row=row, column=1, columnspan=2, sticky='ew', pady=4)
        button = ttk.Button(parent, text='Chọn…', command=command)
        button.grid(row=row, column=3, sticky='ew', padx=(8, 0))
        return entry, button

    def set_tables(self, video: bool) -> None:
        for tab in self.tabs.winfo_children():
            tab.destroy()
        self.views.clear()
        if str(self.preview) in self.results.panes():
            self.results.forget(self.preview)
        if video:
            self.add_table('events.csv', 'Lượt qua kiểm tra tự động', EVENT_COLUMNS)
            self.add_table('unique_plates.csv', 'Biển số duy nhất tự động', UNIQUE_COLUMNS)
            self.add_table('review_events.csv', 'Cần xem lại', REVIEW_COLUMNS)
        else:
            tree = self.add_table('results.csv', 'Kết quả ảnh', IMAGE_COLUMNS)
            tree.bind('<<TreeviewSelect>>', self.resize_preview)
            self.results.add(self.preview, weight=2)
            self.clear_preview()

    def add_table(self, filename, title, columns):
        tab = ttk.Frame(self.tabs, padding=3)
        self.tabs.add(tab, text=title)
        keys = [key for key, _, _ in columns]
        tree = ttk.Treeview(tab, columns=keys, show='headings', selectmode='browse')
        for key, title, width in columns:
            tree.heading(key, text=title)
            tree.column(key, width=width, minwidth=55, anchor='w' if key == 'image' else 'center')
        vertical = ttk.Scrollbar(tab, orient='vertical', command=tree.yview)
        horizontal = ttk.Scrollbar(tab, orient='horizontal', command=tree.xview)
        tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        vertical.pack(side='right', fill='y')
        horizontal.pack(side='bottom', fill='x')
        tree.pack(side='left', expand=True, fill='both')
        self.views[filename] = tree
        return tree

    def change_mode(self, _=None):
        self.source.set('')
        self.clear_result()
        if self.mode.get() == 'Video':
            self.video_options.grid()
        else:
            self.video_options.grid_remove()
        self.status.set('Chọn đường dẫn đầu vào.')

    def choose_source(self):
        mode = self.mode.get()
        if mode == 'Thư mục ảnh':
            selected = filedialog.askdirectory(parent=self.root, title='Chọn thư mục ảnh')
        else:
            kinds = [('Video', '*.mp4 *.avi *.mov *.mkv *.webm *.m4v')] if mode == 'Video' else [
                ('Ảnh', '*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff')]
            selected = filedialog.askopenfilename(parent=self.root, title='Chọn tệp',
                                                  filetypes=kinds + [('Tất cả tệp', '*')])
        if selected:
            self.source.set(selected)

    def choose_destination(self):
        selected = filedialog.askdirectory(parent=self.root, title='Chọn nơi lưu kết quả')
        if selected:
            self.destination.set(selected)

    def clear_result(self):
        self.result = None
        self.review_source = None
        self.review_rows.clear()
        self.decisions.clear()
        self.audited.set('')
        self.set_tables(self.mode.get() == 'Video')
        self.summary.set('Kết quả sẽ xuất hiện sau khi nhận dạng.')
        self.bar.stop()
        self.bar.configure(mode='determinate', value=0)
        self.open_dir.configure(state='disabled')
        self.open_video.configure(state='disabled')
        self.review_button.configure(state='disabled')

    def start(self):
        if self.busy:
            return
        source_text = self.source.get().strip().strip('"')
        dest_text = self.destination.get().strip().strip('"')
        source = Path(source_text).expanduser()
        mode = self.mode.get()
        exists = source.is_dir() if mode == 'Thư mục ảnh' else source.is_file()
        if not source_text or not exists:
            messagebox.showerror('Đầu vào chưa hợp lệ', 'Hãy chọn tệp hoặc thư mục tồn tại.', parent=self.root)
            return
        try:
            stride = int(self.advanced.get()) if mode == 'Video' else 3
            if stride < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror('Bước khung hình chưa hợp lệ', 'Nhập một số nguyên từ 1 trở lên.', parent=self.root)
            return
        destination = Path(dest_text).expanduser().resolve() if dest_text else ROOT / 'outputs' / 'gui'
        if mode == 'Thư mục ảnh' and destination.is_relative_to(source.resolve()):
            messagebox.showerror('Nơi lưu chưa hợp lệ', 'Chọn nơi lưu bên ngoài thư mục ảnh đầu vào.', parent=self.root)
            return

        self.clear_result()
        self.set_busy(True)
        self.status.set('Đang nạp mô hình nhận dạng…')
        self.bar.configure(mode='indeterminate')
        self.bar.start(16)
        Thread(target=self.work, args=(mode, source.resolve(), destination, stride)).start()
        self.root.after(60, self.poll)

    def work(self, mode, source, destination, stride):
        last_update = 0.0

        def progress(done, total):
            nonlocal last_update
            now = monotonic()
            if now - last_update >= .08 or done == total:
                self.messages.put(('progress', (done, total)))
                last_update = now

        try:
            cv2.setNumThreads(1)
            torch.set_num_threads(2)
            recognizer = Recognizer(ROOT / 'models', DEFAULT_CONFIDENCE)
            destination.mkdir(parents=True, exist_ok=True)
            output = Path(mkdtemp(prefix=f'{source.stem[:60]}_', dir=destination))
            review_source = None
            if mode == 'Video':
                frames, _, events, plates = run_video(source, output, recognizer, stride, DEFAULT_MIN_HITS, progress)
                info = json.loads((output / 'video_summary.json').read_text(encoding='utf-8'))
                file_info = source.stat()
                review_source = source, file_info.st_size, file_info.st_mtime_ns
                review = info['review_appearances']
                if info['status'] == 'no_plate':
                    summary = f'{frames} khung hình · Không phát hiện biển số'
                else:
                    summary = f'{frames} khung hình · {events} lượt tự động · {plates} biển duy nhất · {review} cần xem lại'
                tables = {name: table_rows(output / name) for name in ('events.csv', 'unique_plates.csv', 'review_events.csv')}
            else:
                images, readings = run_images(source, output, recognizer, False, progress)
                tables = {'results.csv': table_rows(output / 'results.csv')}
                if mode == 'Ảnh' and readings == 0:
                    state = tables['results.csv'][0]['status']
                    summary = f'{STATUSES[state]} · 0 biển số đã xác nhận'
                else:
                    summary = f'{images} ảnh đã xử lý · {readings} biển số đã xác nhận'
            self.messages.put(('done', (output, summary, tables, review_source)))
        except Exception as exc:
            self.messages.put(('error', str(exc)))

    def set_busy(self, busy):
        self.busy = busy
        state = 'disabled' if busy else 'normal'
        self.mode_box.configure(state='disabled' if busy else 'readonly')
        for widget in (self.source_entry, self.dest_entry, self.source_button, self.dest_button,
                       self.start_button, self.stride):
            widget.configure(state=state)

    def poll(self):
        try:
            while True:
                kind, values = self.messages.get_nowait()
                if kind == 'progress':
                    done, total = values
                    if self.mode.get() == 'Video':
                        percent = f' ({min(99, round(100 * done / total))}%)' if total else ''
                        self.status.set(f'Đang xử lý video{percent}…')
                    else:
                        self.status.set(f'Đang xử lý {done}/{total} ảnh…')
                    if total > 0:
                        self.bar.stop()
                        self.bar.configure(mode='determinate', value=min(99, 100 * done / total))
                    continue

                self.bar.stop()
                self.set_busy(False)
                self.bar.configure(mode='determinate', value=0 if kind == 'error' else 100)
                if kind == 'error':
                    self.status.set('Không thể hoàn tất xử lý.')
                    messagebox.showerror('Lỗi xử lý', values, parent=self.root)
                else:
                    self.show_result(*values)
                return
        except Empty:
            self.root.after(60, self.poll)

    def show_result(self, output, summary, tables, review_source):
        self.result = output
        self.summary.set(summary)
        self.status.set('Hoàn tất. Xem đầy đủ trong CSV.' if any(len(rows) == RESULT_LIMIT for rows in tables.values())
                        else 'Xử lý hoàn tất.')
        self.open_dir.configure(state='normal')
        if 'events.csv' in tables:
            self.open_video.configure(state='normal')
            self.review_source = review_source
            self.review_rows = {row['track_id']: row for name in ('events.csv', 'review_events.csv') for row in tables[name]}
            if self.review_rows:
                self.review_button.configure(state='normal')
                self.audited.set('Đã đối chiếu: 0 biển số')
        for name, rows in tables.items():
            tree = self.views[name]
            for row in rows:
                labels = {'status': STATUSES, 'reason': REASONS}
                values = [labels.get(key, {}).get(row[key], row[key]) for key in tree['columns']]
                tree.insert('', 'end', values=values)
            if name == 'results.csv' and rows:
                first = tree.get_children()[0]
                tree.selection_set(first)
                tree.focus(first)

    def clear_preview(self, message='Chọn một dòng để xem ảnh.'):
        self.preview_image = None
        self.image_label.configure(image='', text=message)

    def resize_preview(self, _=None):
        tree = self.views.get('results.csv')
        if self.result is None or tree is None or not tree.selection():
            return
        relative = tree.set(tree.selection()[0], 'image')
        path = self.result / 'annotated' / relative
        try:
            with Image.open(path) as image:
                width = max(100, self.preview.winfo_width() - 24)
                height = max(100, self.preview.winfo_height() - 12)
                image.thumbnail((width, height), Image.Resampling.LANCZOS)
                self.preview_image = ImageTk.PhotoImage(image)
            self.image_label.configure(image=self.preview_image, text='')
        except (OSError, ValueError):
            self.clear_preview('Ảnh này không có bản xem trước.')

    def open_path(self, path):
        try:
            os.startfile(path)
        except (AttributeError, OSError) as exc:
            messagebox.showerror('Không mở được kết quả', f'{path}\n{exc}', parent=self.root)

    def open_output(self):
        if self.result:
            self.open_path(self.result)

    def play_video(self):
        if self.result:
            self.open_path(self.result / 'annotated.mp4')

    def open_review(self):
        row = None
        for name in ('events.csv', 'review_events.csv'):
            table = self.views.get(name)
            if table is not None and str(table.master) == self.tabs.select() and table.selection():
                row = self.review_rows[table.set(table.selection()[0], 'track_id')]
                break
        if row is None:
            messagebox.showinfo('Chọn lượt để đối chiếu', 'Chọn một dòng trong bảng lượt tự động hoặc bảng Cần xem lại.', parent=self.root)
            return
        try:
            source, size, updated = self.review_source
            info = source.stat()
            if (info.st_size, info.st_mtime_ns) != (size, updated):
                raise ValueError('Video gốc đã thay đổi. Hãy xử lý lại video trước khi đối chiếu.')
            capture = cv2.VideoCapture(str(source))
            try:
                frame_index = int(row['review_frame'])
                if not capture.isOpened() or not capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
                    raise ValueError('Không thể chuyển tới khung hình cần đối chiếu.')
                ok, frame = capture.read()
                position = capture.get(cv2.CAP_PROP_POS_FRAMES)
            finally:
                capture.release()
            if not ok or (position > 0 and round(position) != frame_index + 1):
                raise ValueError('Không đọc được khung hình cần đối chiếu trong video gốc.')
            box = tuple(int(row[key]) for key in ('x1', 'y1', 'x2', 'y2'))
            crop = context_crop(frame, box, (.25, .35))
        except (OSError, ValueError, cv2.error) as exc:
            messagebox.showerror('Không thấy khung đối chiếu', str(exc), parent=self.root)
            return

        dialog = tk.Toplevel(self.root)
        dialog.title(f'Đối chiếu lượt {row["track_id"]}')
        dialog.transient(self.root)
        dialog.resizable(False, False)
        panel = ttk.Frame(dialog, padding=16)
        panel.pack(fill='both', expand=True)
        preview = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        preview = preview.resize((480, max(75, min(280, round(480 * preview.height / preview.width)))), Image.Resampling.LANCZOS)
        display = ImageTk.PhotoImage(preview, master=dialog)
        image_label = ttk.Label(panel, image=display)
        image_label.image = display
        image_label.pack(pady=(0, 8))
        ttk.Label(panel, text=f'Khung {row["review_frame"]} · Lượt từ {row["start_s"]} s đến {row["end_s"]} s').pack(anchor='w')
        ttk.Label(panel, text='Nhập biển số bạn nhìn rõ trên ảnh để đưa lượt này vào số đã đối chiếu.').pack(anchor='w', pady=(8, 4))
        existing = self.decisions.get(row['track_id'], {})
        plate = tk.StringVar(value=existing.get('plate', ''))
        entry = ttk.Entry(panel, textvariable=plate, width=24)
        entry.pack(anchor='w')
        def finish(decision):
            try:
                updated = dict(self.decisions)
                updated[row['track_id']] = review_decision(row['track_id'], decision, plate.get())
                audited = reviewed_plates(list(self.review_rows.values()), updated)
                save_csv(self.result / 'review_decisions.csv', DECISION_FIELDS, updated.values())
                save_csv(self.result / 'reviewed_unique_plates.csv', UNIQUE_FIELDS, audited)
                self.decisions = updated
                self.audited.set(f'Đã đối chiếu: {len(audited)} biển số')
                dialog.destroy()
            except (ValueError, OSError) as exc:
                messagebox.showerror('Chưa lưu được đối chiếu', str(exc), parent=dialog)

        actions = ttk.Frame(panel)
        actions.pack(fill='x', pady=(12, 0))
        ttk.Button(actions, text='Xác nhận biển đã nhập', style='Primary.TButton', command=lambda: finish('accepted')).pack(side='left')
        ttk.Button(actions, text='Không xác nhận lượt', command=lambda: finish('rejected')).pack(side='left', padx=7)
        ttk.Button(actions, text='Để sau', command=dialog.destroy).pack(side='left')
        dialog.update_idletasks()
        dialog.grab_set()
        entry.focus_set()

    def close(self):
        if self.busy:
            self.status.set('Vui lòng chờ xử lý xong trước khi đóng cửa sổ.')
        else:
            self.root.destroy()


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == '__main__':
    main()
