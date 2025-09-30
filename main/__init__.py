from flask import Blueprint

main_bp=Blueprint('main', __name__,url_prefix='/main')

from . import main,sound

