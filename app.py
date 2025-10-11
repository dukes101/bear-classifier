from fastai.vision.all import *
import gradio as gr

learn = load_learner('C:\Users\hurst\OneDrive\Desktop\AI-Journey\bear_classification\bear_image_classification.model.pkl')

categories = ('black', 'grizzly', 'teddy')

def classify_image(img):
    pred,idx,probs = learn.predict(img)
    return dict(zip(categories, map(float,probs)))

image = gr.Image(type='pil')
label = gr.Label()
examples = ['black.jpg', 'grizzly.jpg', 'teddy.jpg']

intf = gr.Interface(fn=classify_image, inputs=image, outputs=label, examples=examples)
intf.launch(inline=False)