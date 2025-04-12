from flask import render_template ,url_for,flash,redirect,request
from Foodimg2Ing import app
from Foodimg2Ing.output import output
from flask import request, jsonify
from Foodimg2Ing.utils.chatbot import get_chat_response
import os

@app.route('/',methods=['GET'])
def home():
    return render_template('home.html')

@app.route('/about',methods=['GET'])
def about():
    return render_template('about.html')

@app.route('/',methods=['POST','GET'])
def predict():
    imagefile=request.files['imagefile']
    image_path=os.path.join(app.root_path,'static/demo_imgs',imagefile.filename)
    imagefile.save(image_path)
    img="/demo_imgs/"+imagefile.filename
    title,ingredients,recipe = output(image_path)
    
    return render_template('predict.html',title=title,ingredients=ingredients,recipe=recipe,img=img)

@app.route('/<samplefoodname>')
def predictsample(samplefoodname):
    imagefile=os.path.join(app.root_path,'static/images',str(samplefoodname)+".jpg")
    img="/images/"+str(samplefoodname)+".jpg"
    title,ingredients,recipe = output(imagefile)
    return render_template('predict.html',title=title,ingredients=ingredients,recipe=recipe,img=img)


@app.route('/ask', methods=['POST'])
def ask():
    data = request.get_json()
    user_query = data['query']

    # Custom instruction for food domain
    food_context = "You are a helpful AI food assistant. Only answer questions related to food, nutrition, ingredients, or recipes. and generate only 100 words"

    final_query = f"{food_context} User asked: {user_query}"

    response = get_chat_response(final_query)
    return jsonify({'response': response})
