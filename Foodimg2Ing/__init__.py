from flask import Flask

from dotenv import load_dotenv
import os
app = Flask(__name__,template_folder='Templates')


from Foodimg2Ing import routes
load_dotenv() 