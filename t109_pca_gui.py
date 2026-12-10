
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

df = None
X = None
y = None
X_scaled = None
pca = None

root = tk.Tk()
root.title("Principal Component Analysis - PCA")
root.geometry("1100x750")
root.configure(bg="#eef2f7")

title = tk.Label(
    root,
    text="Principal Component Analysis (PCA)",
    font=("Arial", 22, "bold"),
    bg="#263b5e",
    fg="white",
    pady=15
)
title.pack(fill="x")

button_frame = tk.Frame(root, bg="#eef2f7")
button_frame.pack(pady=15)

def load_dataset():
    global df, X, y

    file_path = filedialog.askopenfilename(
        filetypes=[("CSV Files", "*.csv")]
    )

    if file_path:
        try:
            df = pd.read_csv("iris.csv")

            X = df[['SepalLengthCm', 'SepalWidthCm',
                    'PetalLengthCm', 'PetalWidthCm']]

            y = df['Species']

            for item in tree.get_children():
                tree.delete(item)

            tree["columns"] = list(df.columns)
            tree["show"] = "headings"

            for col in df.columns:
                tree.heading(col, text=col)
                tree.column(col, width=140)

            for _, row in df.head(10).iterrows():
                tree.insert("", "end", values=list(row))

            status.config(
                text=f"Dataset Loaded Successfully! "
                     f"Rows: {df.shape[0]} | Columns: {df.shape[1]}"
            )

        except Exception as e:
            messagebox.showerror("Error", str(e))

def perform_pca():
    global X_scaled, pca

    if df is None:
        messagebox.showwarning("Warning", "Load dataset first!")
        return

    try:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        pca = PCA()
        X_pca = pca.fit_transform(X_scaled)

        variance = pca.explained_variance_ratio_ * 100
        cumulative = np.cumsum(variance)

        result_text.delete("1.0", tk.END)

        result_text.insert(
            tk.END,
            "PCA RESULTS\n\n"
        )

        result_text.insert(
            tk.END,
            f"Original Features: {X.shape[1]}\n"
        )

        result_text.insert(
            tk.END,
            f"Selected Components: 2\n\n"
        )

        for i, v in enumerate(variance):
            result_text.insert(
                tk.END,
                f"PC{i+1}: {v:.2f}% variance\n"
            )

        result_text.insert(
            tk.END,
            f"\nCumulative Variance (2 PCs): "
            f"{cumulative[1]:.2f}%\n"
        )

        result_text.insert(
            tk.END,
            f"Reduced Dimensions: 2\n"
        )

        plot_graphs(variance, cumulative, X_pca)

    except Exception as e:
        messagebox.showerror("Error", str(e))

def plot_graphs(variance, cumulative, X_pca):

    for widget in graph_frame.winfo_children():
        widget.destroy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].bar(
        ['PC1', 'PC2', 'PC3', 'PC4'],
        variance
    )
    axes[0].set_title("Explained Variance")
    axes[0].set_ylabel("Variance (%)")

    axes[1].plot(
        range(1, 5),
        cumulative,
        marker='o'
    )
    axes[1].axhline(
        y=95,
        color='red',
        linestyle='--'
    )
    axes[1].set_title("Cumulative Variance")
    axes[1].set_xlabel("Components")
    axes[1].set_ylabel("Variance (%)")
    axes[1].set_xticks(range(1, 5))
    axes[1].grid()

    colors = pd.factorize(y)[0]

    scatter = axes[2].scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=colors,
        cmap='viridis',
        s=40
    )

    axes[2].set_title("PCA 2D Visualization")
    axes[2].set_xlabel("Principal Component 1")
    axes[2].set_ylabel("Principal Component 2")

    handles, _ = scatter.legend_elements()
    axes[2].legend(
        handles,
        list(pd.unique(y)),
        title="Species"
    )

    fig.tight_layout()

    canvas = FigureCanvasTkAgg(fig, master=graph_frame)
    canvas.draw()
    canvas.get_tk_widget().pack(fill="both", expand=True)

    plt.close(fig)

load_btn = tk.Button(
    button_frame,
    text="Load Dataset",
    command=load_dataset,
    bg="#2874a6",
    fg="white",
    font=("Arial", 12, "bold"),
    padx=20,
    pady=10
)
load_btn.grid(row=0, column=0, padx=10)

pca_btn = tk.Button(
    button_frame,
    text="Perform PCA",
    command=perform_pca,
    bg="#239b56",
    fg="white",
    font=("Arial", 12, "bold"),
    padx=20,
    pady=10
)
pca_btn.grid(row=0, column=1, padx=10)

status = tk.Label(
    root,
    text="Please load the Iris dataset",
    font=("Arial", 11),
    bg="#eef2f7",
    fg="#263b5e"
)
status.pack(pady=5)

main_frame = tk.Frame(root, bg="#eef2f7")
main_frame.pack(fill="both", expand=True, padx=15, pady=10)

left_frame = tk.LabelFrame(
    main_frame,
    text="Dataset Preview",
    font=("Arial", 12, "bold"),
    bg="white"
)
left_frame.pack(side="left", fill="both", expand=True, padx=5)

tree = ttk.Treeview(left_frame, height=10)
tree.pack(fill="both", expand=True, padx=5, pady=5)

right_frame = tk.LabelFrame(
    main_frame,
    text="PCA Results",
    font=("Arial", 12, "bold"),
    bg="white"
)
right_frame.pack(side="right", fill="both", expand=True, padx=5)

result_text = tk.Text(
    right_frame,
    height=12,
    font=("Arial", 11),
    wrap="word"
)
result_text.pack(fill="both", expand=True, padx=5, pady=5)

graph_frame = tk.LabelFrame(
    root,
    text="PCA Visualizations",
    font=("Arial", 12, "bold"),
    bg="white"
)
graph_frame.pack(fill="both", expand=True, padx=15, pady=10)

root.mainloop()
