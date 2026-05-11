import logging
import os
from logging.handlers import RotatingFileHandler

def setup_logger(name="ANPR", log_file="app.log", level=logging.INFO):
    """Sets up a logger with both console and rotating file handlers."""
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # Console Handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # Rotating File Handler
    file_handler = RotatingFileHandler(log_file, maxBytes=5*1024*1024, backupCount=5)
    file_handler.setFormatter(formatter)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Avoid duplicate handlers if setup is called multiple times
    if not logger.handlers:
        logger.addHandler(console_handler)
        logger.addHandler(file_handler)

    return logger

# Create a default logger instance
logger = setup_logger(log_file=os.getenv("LOG_FILE", "app.log"), level=logging.DEBUG)
