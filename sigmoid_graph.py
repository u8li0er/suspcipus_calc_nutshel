import FreeSimpleGUI as sg
import matplotlib.pyplot as plt
import matplotlib.backends.backend_tkagg as tkagg
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np

def draw_figure(canvas, figure):
    figure_canvas_agg = FigureCanvasTkAgg(figure, canvas)
    figure_canvas_agg.draw()
    figure_canvas_agg.get_tk_widget().pack(side='top', fill='both', expand=1)
    return figure_canvas_agg

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# グラフ作成
fig, ax = plt.subplots(figsize=(7, 5))
x = np.linspace(-10, 10, 400)
y = sigmoid(x)

ax.plot(x, y, color='royalblue', linewidth=2.5)
ax.axhline(0.5, color='gray', linestyle='--', linewidth=1, label='y = 0.5')
ax.axvline(0, color='gray', linestyle='--', linewidth=1)
ax.set_title('Sigmoid Function', fontsize=14)
ax.set_xlabel('x', fontsize=12)
ax.set_ylabel('σ(x)', fontsize=12)
ax.set_ylim(-0.05, 1.05)
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()

# GUIレイアウト
layout = [[sg.Canvas(key='-CANVAS-')],
          [sg.Button('Close')]]

window = sg.Window('Sigmoid Function', layout, finalize=True)
draw_figure(window['-CANVAS-'].TKCanvas, fig)

while True:
    event, _ = window.read()
    if event in (sg.WIN_CLOSED, 'Close'):
        break

window.close()
plt.close()
