import FreeSimpleGUI as sg

layout = [[sg.Text('Hello, World!')],
          [sg.Button('OK')]]

window = sg.Window('Hello', layout)

while True:
    event, values = window.read()
    if event in (sg.WIN_CLOSED, 'OK'):
        break

window.close()
