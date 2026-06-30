import logging

logger = logging.getLogger("app")
logger.setLevel(logging.INFO)
logger.propagate = False

handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter("%(asctime)s - %(filename)s:%(lineno)d - %(funcName)s - %(levelname)s - %(message)s", "%Y-%m-%d %H:%M:%S"))

logger.addHandler(handler)