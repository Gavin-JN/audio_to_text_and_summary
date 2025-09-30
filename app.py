import os

from flask import Flask, render_template

from main import main_bp

app = Flask(__name__)



app.secret_key = os.urandom(24)

app.register_blueprint(main_bp)

@app.route('/')
def home():
    return render_template('introduce.html')

if __name__ == '__main__':
    app.run(debug=True,threaded=True)
