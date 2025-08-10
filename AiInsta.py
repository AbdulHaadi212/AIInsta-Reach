import os
import threading
import math
import random
from datetime import datetime
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageStat
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor

# Optional NLTK sentiment (used if available)
try:
    import nltk
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    nltk.download("vader_lexicon", quiet=True)
    sid = SentimentIntensityAnalyzer()
except Exception:
    sid = None

# Optional OpenCV face count
try:
    import cv2
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cv2_available = True
except Exception:
    cv2_available = False
    face_cascade = None

# -------------------------
# Helpers
# -------------------------
def clamp(v, m=255):
    try:
        return max(0, min(m, int(round(v))))
    except Exception:
        return 0

def hex_to_rgb(hexc):
    h = hexc.lstrip("#")
    return tuple(int(h[i:i+2],16) for i in (0,2,4))

def blend_hex(a,b,t):
    ar = int(a[1:3],16); ag=int(a[3:5],16); ab=int(a[5:7],16)
    br = int(b[1:3],16); bg=int(b[3:5],16); bb=int(b[5:7],16)
    rr = int(ar + (br-ar)*t); rg = int(ag + (bg-ag)*t); rb = int(ab + (bb-ab)*t)
    return '#%02x%02x%02x'%(rr,rg,rb)

# Rounded-rectangle helper (no unsupported args)
def create_rounded_rect(canvas, x1, y1, x2, y2, r=8, **kwargs):
    """
    Draws a rounded rectangle using a smooth polygon. Returns the created item id.
    """
    points = [
        x1+r, y1,
        x2-r, y1,
        x2, y1,
        x2, y1+r,
        x2, y2-r,
        x2, y2,
        x2-r, y2,
        x1+r, y2,
        x1, y2,
        x1, y2-r,
        x1, y1+r,
        x1, y1
    ]
    return canvas.create_polygon(points, smooth=True, **kwargs)

# Image/Text feature helpers
def image_brightness_contrast(img):
    s = ImageStat.Stat(img.convert("L"))
    brightness = float(s.mean[0])
    contrast = float(s.stddev[0])
    return brightness, contrast

def image_colorfulness(img):
    a = np.asarray(img.convert("RGB")).astype("float")
    R, G, B = a[:,:,0], a[:,:,1], a[:,:,2]
    rg = np.abs(R-G)
    yb = np.abs(0.5*(R+G) - B)
    std_rg, std_yb = np.std(rg), np.std(yb)
    mean_rg, mean_yb = np.mean(rg), np.mean(yb)
    colorfulness = math.sqrt(std_rg**2 + std_yb**2) + 0.3*math.sqrt(mean_rg**2 + mean_yb**2)
    return float(colorfulness)

def dominant_colors(img, k=3):
    small = img.copy().resize((120,120))
    arr = np.asarray(small).reshape(-1,3)/255.0
    # robust centroids init
    idx = np.random.choice(len(arr), k, replace=False)
    centroids = arr[idx]
    for _ in range(6):
        d = np.linalg.norm(arr[:,None,:] - centroids[None,:,:], axis=2)
        labels = d.argmin(axis=1)
        for j in range(k):
            if (labels==j).any():
                centroids[j] = arr[labels==j].mean(axis=0)
    colors = [tuple((c*255).astype(int)) for c in centroids]
    return colors

def face_count_opencv(path):
    if not cv2_available or not path:
        return -1
    img = cv2.imread(path)
    if img is None:
        return -1
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30,30))
    return int(len(faces))

def caption_sentiment_score(text):
    text = (text or "").strip()
    if not text:
        return 0.0
    if sid:
        return float(sid.polarity_scores(text)["compound"])
    pos = {"love","great","amazing","awesome","best","wow","happy","excited","😍","🔥"}
    neg = {"bad","hate","sad","terrible","worst","angry","disappointed"}
    words = set(w.lower().strip(".,!?") for w in text.split())
    score = (len(words & pos) - len(words & neg)) / max(1, len(words))
    return float(max(-1.0, min(1.0, score)))

def hashtag_quality_score(tags_text):
    tags = [t.strip().lstrip('#') for t in (tags_text or "").replace(",", " ").split() if t.strip()]
    if not tags:
        return 0.0
    n = len(tags)
    avg_len = sum(len(t) for t in tags)/n
    uniq = len(set(tags))
    score = (uniq/n) * (1.0 / (1.0 + abs(avg_len - 8)/8))
    return float(score)

# -------------------------
# Synthetic dataset + offline model
# -------------------------
def create_synthetic_dataset(n=1000, seed=1):
    random.seed(seed); np.random.seed(seed)
    rows=[]
    for i in range(n):
        brightness = random.uniform(30,230)
        contrast = random.uniform(5,80)
        colorfulness = random.uniform(5,80)
        faces = random.choice([0,1,2,3])
        caption_len = random.randint(0,200)
        caption_sent = random.uniform(-1,1)
        hashtag_score = random.uniform(0,1)
        base_likes = 50 + colorfulness*2 + (brightness-128)*0.5 + faces*70 + max(0,caption_sent)*90 + hashtag_score*140
        likes = max(0, int(base_likes + np.random.normal(0,80)))
        comments = max(0,int(likes * random.uniform(0.02,0.12)))
        rows.append(dict(brightness=brightness,contrast=contrast,colorfulness=colorfulness,faces=faces,
                         caption_len=caption_len,caption_sent=caption_sent,hashtag_score=hashtag_score,
                         likes=likes,comments=comments))
    return pd.DataFrame(rows)

_sdf = create_synthetic_dataset()
feature_names = ["brightness","contrast","colorfulness","faces","caption_len","caption_sent","hashtag_score"]
X = _sdf[feature_names]
y_l = _sdf["likes"]; y_c = _sdf["comments"]
_model_likes = RandomForestRegressor(n_estimators=100, random_state=1)
_model_comments = RandomForestRegressor(n_estimators=100, random_state=2)
_model_likes.fit(X, y_l)
_model_comments.fit(X, y_c)

# -------------------------
# HoverButton using create_rounded_rect
# -------------------------
class HoverButton(tk.Frame):
    """Custom rounded button with subtle glow on hover."""
    def __init__(self, master, text, command=None, bg="#ff7a59", fg="white", width=140, height=38):
        try:
            parent_bg = master.cget("bg")
        except Exception:
            parent_bg = master["bg"] if "bg" in master.keys() else "#08121a"
        super().__init__(master, bg=parent_bg)
        self.command = command
        self.width = width; self.height = height
        self.bg = bg; self.fg = fg
        self.canvas = tk.Canvas(self, width=width, height=height, bg=parent_bg, highlightthickness=0)
        self.canvas.pack()
        # Rounded rect (no unsupported args)
        self.rect = create_rounded_rect(self.canvas, 2, 2, width-2, height-2, r=8, fill=bg, outline="")
        self.text = self.canvas.create_text(width//2, height//2, text=text, fill=fg, font=("Segoe UI",10,"bold"))
        self.canvas.bind("<Enter>", self.on_enter)
        self.canvas.bind("<Leave>", self.on_leave)
        if command:
            self.canvas.bind("<Button-1>", lambda e: command())
        self._glow_job = None
        self._phase = 0

    def on_enter(self, e=None):
        self._start_glow()

    def on_leave(self, e=None):
        self._stop_glow()

    def _start_glow(self):
        if self._glow_job:
            return
        def step():
            self._phase = (self._phase + 1) % 30
            factor = 1.0 + 0.06 * math.sin(self._phase/30*2*math.pi)
            r,g,b = hex_to_rgb(self.bg)
            r2,g2,b2 = clamp(r*factor), clamp(g*factor), clamp(b*factor)
            hexc = '#%02x%02x%02x'%(r2,g2,b2)
            self.canvas.itemconfigure(self.rect, fill=hexc)
            self._glow_job = self.after(40, step)
        step()

    def _stop_glow(self):
        if self._glow_job:
            self.after_cancel(self._glow_job)
            self._glow_job = None
        self.canvas.itemconfigure(self.rect, fill=self.bg)

# -------------------------
# Main App
# -------------------------
class InstaReachApp:
    def __init__(self, root):
        self.root = root
        root.title("InstaReach Predictor")
        root.geometry("1000x700")
        root.configure(bg="#08121a")
        self.loaded_path=None; self.loaded_img=None; self.tk_img=None; self.last_prediction=None

        # Header with gradient
        header = tk.Canvas(root, height=96, bg=root["bg"], highlightthickness=0)
        header.pack(fill="x", padx=12, pady=(12,0))
        self._draw_gradient(header, 0,0,1000,96, "#7928CA", "#FF0080", "#FF7A59")
        header.create_text(28, 36, anchor="w", text="InstaReach Predictor", font=("Segoe UI",20,"bold"), fill="white")
        header.create_text(28, 62, anchor="w", text="AI-powered post forecast • Predict likes, comments & get smart suggestions (Developed by Abdul Haadi)", font=("Segoe UI",9), fill="#e6eef6")

        # Main content
        content = tk.Frame(root, bg="#08121a")
        content.pack(fill="both", expand=True, padx=12, pady=12)

        left = tk.Frame(content, bg="#0b1419")
        left.pack(side="left", fill="both", expand=True, padx=(0,8))
        right = tk.Frame(content, width=360, bg="#0b1419")
        right.pack(side="right", fill="y", padx=(8,0))

        # Image preview card
        preview_card = tk.Frame(left, bg="#0f1b22", bd=0, relief="flat")
        preview_card.pack(fill="x", pady=6)
        tk.Label(preview_card, text="Image Preview", bg="#0f1b22", fg="#d9eef8", font=("Segoe UI",12,"bold")).pack(anchor="w", padx=10, pady=(8,0))
        self.canvas = tk.Canvas(preview_card, bg="#061018", height=360, highlightthickness=0)
        self.canvas.pack(fill="both", padx=10, pady=10)
        self.canvas.create_text(480,180, text="No image selected\nClick Upload", fill="#7f98a8", font=("Segoe UI",13), justify="center")

        # controls under preview
        ctl = tk.Frame(preview_card, bg="#0f1b22")
        ctl.pack(fill="x", padx=10, pady=(0,12))
        upload_btn = HoverButton(ctl, " Upload Image ", command=self.upload_image, bg="#7f5af0")
        upload_btn.pack(side="left", padx=(0,8))
        clear_btn = HoverButton(ctl, " Clear ", command=self.clear_image, bg="#6fcf97")
        clear_btn.pack(side="left", padx=6)
        predict_btn = HoverButton(ctl, " 🚀 Predict Reach ", command=self.on_predict, bg="#ff7a59")
        predict_btn.pack(side="left", padx=6)
        self.predict_btn_widget = predict_btn

        # inputs card
        input_card = tk.Frame(left, bg="#07131a")
        input_card.pack(fill="x", pady=6)
        tk.Label(input_card, text="Caption", bg="#07131a", fg="#e6eef8").pack(anchor="w", padx=8, pady=(8,0))
        self.caption = tk.Text(input_card, height=4, bg="#08121a", fg="#dff0ff", insertbackground="#fff")
        self.caption.pack(fill="x", padx=8, pady=6)
        tk.Label(input_card, text="Hashtags (space/comma separated)", bg="#07131a", fg="#cfeaf7").pack(anchor="w", padx=8)
        self.tags_var = tk.StringVar()
        ttk.Entry(input_card, textvariable=self.tags_var).pack(fill="x", padx=8, pady=8)

        self.status_lbl = tk.Label(left, text="Ready", bg="#07131a", fg="#9fb2c8")
        self.status_lbl.pack(anchor="w", padx=12, pady=(6,0))

        # Right: results card
        tk.Label(right, text="Predictions & Suggestions", bg="#0b1419", fg="#e6eef8", font=("Segoe UI",12,"bold")).pack(anchor="w", padx=12, pady=(8,4))
        res_card = tk.Frame(right, bg="#07111a")
        res_card.pack(fill="both", expand=True, padx=12, pady=8)

        self.likes_var = tk.StringVar(value="Estimated Likes: —")
        self.comments_var = tk.StringVar(value="Estimated Comments: —")
        tk.Label(res_card, textvariable=self.likes_var, bg="#07111a", fg="#7ef3c6", font=("Segoe UI",13,"bold")).pack(anchor="w", padx=8, pady=(8,2))
        tk.Label(res_card, textvariable=self.comments_var, bg="#07111a", fg="#ffd479", font=("Segoe UI",11,"bold")).pack(anchor="w", padx=8, pady=(0,6))

        tk.Label(res_card, text="Virality", bg="#07111a", fg="#dff0ff").pack(anchor="w", padx=8)
        self.gauge = tk.Canvas(res_card, width=300, height=80, bg="#07111a", highlightthickness=0)
        self.gauge.pack(padx=8, pady=6)
        self.gauge.create_arc(10,10,290,90, start=180, extent=180, style="arc", width=14, outline="#1b2830")
        self.gauge_fill = self.gauge.create_arc(10,10,290,90, start=180, extent=0, style="arc", width=14, outline="#7f5af0")

        tk.Label(res_card, text="Suggestions", bg="#07111a", fg="#dff0ff").pack(anchor="w", padx=8)
        self.sugg = tk.Text(res_card, height=9, bg="#07111a", fg="#dff0ff", borderwidth=0)
        self.sugg.pack(fill="both", padx=8, pady=6)
        self.sugg.config(state="disabled")

        ttk.Button(right, text="Feature Impact", command=self.show_feature_chart).pack(padx=12, pady=(6,8))

        # internal
        self.col_swatches = []
        self.feature_names = feature_names

    # ---------- helpers ----------
    def _draw_gradient(self, canvas, x1,y1,x2,y2, c1, c2, c3=None):
        steps = 200
        for i in range(steps):
            t = i/(steps-1)
            if c3 is None:
                hexc = blend_hex(c1,c2,t)
            else:
                hexc = blend_hex(c1,c2, t*2) if t < 0.5 else blend_hex(c2,c3, (t-0.5)*2)
            x = x1 + (x2-x1)*t
            canvas.create_line(x, y1, x, y2, fill=hexc)

    def status(self, text):
        self.status_lbl.config(text=text)

    def upload_image(self):
        p = filedialog.askopenfilename(title="Select image", filetypes=[("Images","*.png;*.jpg;*.jpeg;*.webp;*.bmp")])
        if not p:
            return
        try:
            img = Image.open(p).convert("RGB")
            self.loaded_path = p
            self.loaded_img = img
            self._render_preview(img)
            self.status("Image loaded.")
        except Exception as e:
            messagebox.showerror("Error", f"Could not load image: {e}")

    def clear_image(self):
        self.loaded_path=None; self.loaded_img=None
        self.canvas.delete("all")
        self.canvas.create_text(480,180, text="No image selected\nClick Upload", fill="#7f98a8", font=("Segoe UI",13), justify="center")
        self.status("Cleared image.")

    def _render_preview(self, pil):
        w = self.canvas.winfo_width() or 900
        h = self.canvas.winfo_height() or 360
        img = pil.copy()
        img.thumbnail((w-40, h-40))
        self.tk_img = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(w//2, h//2, image=self.tk_img)
        info = f"{img.width}x{img.height} • {os.path.basename(self.loaded_path or '')}"
        self.canvas.create_rectangle(14,14,220,42, fill="#071a20", outline="")
        self.canvas.create_text(116,28, text=info, fill="#9fb2c8", font=("Segoe UI",9))

    def on_predict(self):
        caption = self.caption.get("1.0","end").strip()
        tags = self.tags_var.get().strip()
        self.status("Predicting...")
        threading.Thread(target=self._predict_worker, args=(self.loaded_path, self.loaded_img, caption, tags), daemon=True).start()

    def _predict_worker(self, path, pil, caption, tags):
        # features
        if pil:
            brightness, contrast = image_brightness_contrast(pil)
            colorfulness = image_colorfulness(pil)
            dom = dominant_colors(pil, k=3)
            faces = face_count_opencv(path) if path else -1
            if faces < 0:
                faces = 1 if colorfulness < 40 and brightness > 60 else 0
        else:
            brightness, contrast, colorfulness, dom, faces = 120.0, 30.0, 18.0, [(120,120,120)], 0

        caption_len = len(caption)
        caption_sent = caption_sentiment_score(caption)
        hashtag_score = hashtag_quality_score(tags)

        # Pass DataFrame with column names to avoid sklearn warnings
        feat_df = pd.DataFrame([{
            "brightness": brightness,
            "contrast": contrast,
            "colorfulness": colorfulness,
            "faces": faces,
            "caption_len": caption_len,
            "caption_sent": caption_sent,
            "hashtag_score": hashtag_score
        }], columns=self.feature_names)

        likes = int(max(0, _model_likes.predict(feat_df)[0]))
        comments = int(max(0, _model_comments.predict(feat_df)[0]))

        virality = min(99, int((likes/(likes+200) + max(0,caption_sent)*0.4 + hashtag_score*0.6)*50))

        suggestions = []
        if caption_len < 20:
            suggestions.append("Make your caption more engaging — ask a question or add an emoji.")
        if caption_sent < -0.2:
            suggestions.append("Use a more positive tone for higher engagement.")
        if hashtag_score < 0.3:
            suggestions.append("Add 5-7 focused hashtags (mix niche + broad).")
        if faces >= 1:
            suggestions.append("Faces detected — great! People-centered shots perform well.")
        if colorfulness < 18:
            suggestions.append("Boost colors/contrast to make the image pop.")

        sugg_text = "• " + "\n• ".join(suggestions) if suggestions else "Looks great! Try posting at peak hours."

        details = dict(brightness=brightness, contrast=contrast, colorfulness=colorfulness, faces=faces,
                       caption_sent=round(caption_sent,3), hashtag_score=round(hashtag_score,3),
                       likes_pred=likes, comments_pred=comments, virality=virality, dom_colors=dom)

        self.root.after(0, lambda: self._update_results(details, sugg_text))

    def _update_results(self, details, sugg_text):
        self.likes_var.set(f"Estimated Likes: {details['likes_pred']:,}")
        self.comments_var.set(f"Estimated Comments: {details['comments_pred']:,}")
        self.last_prediction = details
        extent = int((details['virality']/100.0)*180)
        self.gauge.delete("gtext"); self.gauge.delete("fill")
        self.gauge.create_arc(10,10,290,90, start=180, extent=extent, style="arc", width=14, outline="#7f5af0", tags="fill")
        self.gauge.create_text(150,50, text=f"{details['virality']}%  Virality", fill="#dff0ff", font=("Segoe UI",10), tags="gtext")
        self.sugg.config(state="normal"); self.sugg.delete("1.0","end"); self.sugg.insert("1.0", sugg_text); self.sugg.config(state="disabled")
        self._draw_swatches(details.get("dom_colors", []))
        self.status("Prediction done.")

    def _draw_swatches(self, cols):
        self.canvas.delete("swatch")
        if not cols: return
        w = self.canvas.winfo_width() or 760
        h = self.canvas.winfo_height() or 360
        x = 14; y = h-28
        for c in cols:
            hexc = '#%02x%02x%02x' % c
            self.canvas.create_rectangle(x,y,x+36,y+20, fill=hexc, outline="#000", tags="swatch")
            x += 42

    def export_report(self):
        if not self.last_prediction:
            messagebox.showwarning("No prediction", "Run a prediction first.")
            return
        fname = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV","*.csv")])
        if not fname: return
        df = pd.DataFrame([{
            "timestamp": datetime.utcnow().isoformat(),
            **self.last_prediction
        }])
        df.to_csv(fname, index=False)
        messagebox.showinfo("Saved", f"Report saved to {fname}")

    def show_feature_chart(self):
        importances = _model_likes.feature_importances_
        names = self.feature_names
        fig, ax = plt.subplots(figsize=(6,3))
        ax.barh(names, importances)
        ax.set_title("Feature importance (likes model)")
        plt.tight_layout()
        plt.show()

# -------------------------
# Launch
# -------------------------
def launch_app():
    root = tk.Tk()
    try:
        ttk.Style().theme_use("clam")
    except:
        pass
    app = InstaReachApp(root)
    root.mainloop()

# Run
if __name__ == "__main__":
    launch_app()
else:
    launch_app()
