from fastai.vision.all import *
import gradio as gr

learn = load_learner('model/model.pkl')

categories = ('black', 'grizzly', 'teddy')

def classify_image(img):
    pred,idx,probs = learn.predict(img)
    return dict(zip(categories, map(float,probs)))

image = gr.Image(type='pil')
label = gr.Label()
examples = ['examples/black.jpg', 'examples/grizzly.jpg', 'examples/teddy.jpg', 'examples/panda.jpg', 'examples/racoon.jpg']

intf = gr.Interface(fn=classify_image, inputs=image, outputs=label, examples=examples)
intf.launch(inline=False)