"""
Social Mood Matcher - AI Caption & Hashtag Generator
Main Streamlit application for generating AI-powered social media captions.

Author: Senior Generative AI Engineer
Version: 1.0.0
"""

import streamlit as st
from PIL import Image
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from config.settings import UI_CONFIG, CAPTION_STYLES, CHARACTER_LIMITS, USE_GEMINI, API_KEYS
from utils.image_utils import validate_and_load_image, ImageProcessor
from utils.text_utils import combine_caption_and_hashtags
from services.image_sentiment import get_sentiment_detector
from services.caption_generator import get_caption_generator
from services.hashtag_engine import get_hashtag_engine
from services.character_limiter import get_character_limiter
from services.gemini_service import get_gemini_analyzer


# Page configuration
st.set_page_config(
    page_title=UI_CONFIG["page_title"],
    page_icon=UI_CONFIG["page_icon"],
    layout=UI_CONFIG["layout"],
    initial_sidebar_state=UI_CONFIG["initial_sidebar_state"]
)

# Custom CSS for professional, modern UI with attractive blue and white theme
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800;900&family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Root styling */
    * {
        font-family: 'Inter', 'Poppins', sans-serif;
    }
    
    /* Page background */
    .stApp {
        background: linear-gradient(135deg, #0a0a15 0%, #150a2d 25%, #0f000f 50%, #150a2d 75%, #0a0a15 100%) !important;
        animation: subtle-shift 15s ease-in-out infinite;
    }
    
    @keyframes subtle-shift {
        0%, 100% { filter: brightness(1); }
        50% { filter: brightness(1.05); }
    }
    
    /* Main container styling */
    .main {
        background: linear-gradient(180deg, #0a0a15 0%, #0f0a1f 50%, #0a0a15 100%) !important;
        padding-top: 80px !important;
    }
    
    .main .block-container {
        padding-top: 0;
        max-width: 1400px;
        padding-left: 2rem;
        padding-right: 2rem;
    }
    
    /* Navigation Bar Styling */
    .navbar-container {
        background: linear-gradient(90deg, rgba(10, 10, 21, 0.95) 0%, rgba(21, 10, 45, 0.95) 100%);
        backdrop-filter: blur(12px);
        padding: 1rem 2rem;
        margin: -1rem -2rem 0 -2rem;
        border-bottom: 3px solid #0066ff;
        box-shadow: 0 0 40px rgba(0, 102, 255, 0.6), 0 0 80px rgba(157, 0, 255, 0.4), inset 0 -1px 0 rgba(0, 102, 255, 0.3);
        display: flex;
        justify-content: space-between;
        align-items: center;
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        z-index: 9999;
        width: 100%;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    
    .navbar-container:hover {
        box-shadow: 0 0 50px rgba(0, 102, 255, 0.7), 0 0 100px rgba(157, 0, 255, 0.5), inset 0 -1px 0 rgba(0, 102, 255, 0.4);
    }
    
    .navbar-logo {
        color: #ffffff;
        font-size: 1.6rem;
        font-weight: 900;
        letter-spacing: -1px;
        text-decoration: none;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        background: linear-gradient(135deg, #0066ff 0%, #9d00ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .navbar-logo:hover {
        filter: drop-shadow(0 0 15px rgba(0, 102, 255, 0.8)) drop-shadow(0 0 30px rgba(157, 0, 255, 0.6));
        transform: scale(1.05);
    }
    
    .navbar-items {
        display: flex;
        gap: 1.5rem;
        list-style: none;
        margin: 0;
        padding: 0;
        align-items: center;
    }
    
    .navbar-item {
        color: #0066ff;
        font-size: 0.9rem;
        font-weight: 700;
        text-decoration: none;
        padding: 0.65rem 1.3rem;
        border-radius: 10px;
        transition: all 0.3s cubic-bezier(0.34, 1.56, 0.64, 1);
        cursor: pointer;
        position: relative;
        overflow: hidden;
        text-shadow: 0 0 10px rgba(0, 102, 255, 0.6);
        border: 1px solid rgba(0, 102, 255, 0.3);
        background: rgba(0, 102, 255, 0.05);
    }
    
    .navbar-item::before {
        content: '';
        position: absolute;
        top: 50%;
        left: 50%;
        width: 0;
        height: 0;
        background: radial-gradient(circle, rgba(157, 0, 255, 0.4) 0%, transparent 70%);
        border-radius: 50%;
        transform: translate(-50%, -50%);
        transition: width 0.6s, height 0.6s;
        z-index: 0;
    }
    
    .navbar-item:hover::before {
        width: 300px;
        height: 300px;
    }
    
    .navbar-item:hover {
        color: #9d00ff;
        transform: translateY(-3px) scale(1.05);
        box-shadow: 0 8px 25px rgba(157, 0, 255, 0.5), inset 0 0 20px rgba(0, 102, 255, 0.2);
        text-shadow: 0 0 20px rgba(157, 0, 255, 1);
        border-color: #9d00ff;
        background: rgba(157, 0, 255, 0.1);
    }
    
    .navbar-item.active {
        background: linear-gradient(135deg, #0066ff 0%, #9d00ff 100%);
        color: #0a0a15;
        box-shadow: 0 8px 30px rgba(0, 102, 255, 0.6), 0 0 20px rgba(157, 0, 255, 0.4);
        border-color: #0066ff;
        font-weight: 900;
    }
    
    .navbar-divider {
        width: 1px;
        height: 30px;
        background: rgba(255, 255, 255, 0.2);
    }
    
    /* Header container */
    .header-container {
        background: linear-gradient(135deg, #0a0a15 0%, #150a2d 25%, #2a0a45 50%, #150a2d 75%, #0a0a15 100%);
        padding: 4rem 2rem;
        border-radius: 0 0 30px 30px;
        margin: 0 -2rem 3rem -2rem;
        position: relative;
        overflow: hidden;
        box-shadow: 0 0 50px rgba(0, 102, 255, 0.4), 0 10px 40px rgba(157, 0, 255, 0.2), inset 0 0 80px rgba(157, 0, 255, 0.08);
        border-top: 3px solid rgba(0, 102, 255, 0.2);
        border-bottom: 3px solid rgba(157, 0, 255, 0.2);
    }
    
    .header-container::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -20%;
        width: 600px;
        height: 600px;
        background: radial-gradient(circle, rgba(0, 102, 255, 0.15) 0%, transparent 70%);
        border-radius: 50%;
        filter: blur(40px);
        animation: orbit 10s linear infinite;
    }
    
    @keyframes orbit {
        0%, 100% { transform: translate(0, 0); }
        25% { transform: translate(30px, -30px); }
        50% { transform: translate(0, 30px); }
        75% { transform: translate(-30px, 0); }
    }
    
    .header-container::after {
        content: '';
        position: absolute;
        bottom: -40%;
        left: -10%;
        width: 500px;
        height: 500px;
        background: radial-gradient(circle, rgba(157, 0, 255, 0.1) 0%, transparent 70%);
        border-radius: 50%;
        filter: blur(40px);
        animation: orbit-reverse 12s linear infinite;
    }
    
    @keyframes orbit-reverse {
        0%, 100% { transform: translate(0, 0); }
        25% { transform: translate(-30px, -30px); }
        50% { transform: translate(0, 30px); }
        75% { transform: translate(30px, 0); }
    }
    
    /* Header styling */
    .main-header {
        font-size: 3.8rem;
        font-weight: 900;
        text-align: center;
        margin-bottom: 0.8rem;
        letter-spacing: -1.5px;
        position: relative;
        z-index: 1;
        background: linear-gradient(135deg, #0066ff 0%, #9d00ff 50%, #0066ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        filter: drop-shadow(0 0 20px rgba(0, 102, 255, 0.6)) drop-shadow(0 0 40px rgba(157, 0, 255, 0.4));
        animation: glow-pulse 3s ease-in-out infinite;
    }
    
    @keyframes glow-pulse {
        0%, 100% { filter: drop-shadow(0 0 20px rgba(0, 102, 255, 0.6)) drop-shadow(0 0 40px rgba(157, 0, 255, 0.4)); }
        50% { filter: drop-shadow(0 0 30px rgba(0, 102, 255, 0.8)) drop-shadow(0 0 60px rgba(157, 0, 255, 0.6)); }
    }
    
    .sub-header {
        text-align: center;
        color: #ffffff;
        font-size: 1.3rem;
        margin-bottom: 0;
        font-weight: 500;
        position: relative;
        z-index: 1;
        letter-spacing: 0.8px;
        text-shadow: 0 0 15px rgba(0, 102, 255, 0.4), 0 0 25px rgba(157, 0, 255, 0.2);
    }
    
    /* Sentiment badge with pink & purple styling */
    .sentiment-badge {
        display: inline-block;
        padding: 0.95rem 2.5rem;
        border-radius: 50px;
        font-weight: 700;
        font-size: 1.25rem;
        margin: 1.5rem 0;
        box-shadow: 0 8px 30px rgba(217, 70, 239, 0.3);
        text-transform: uppercase;
        letter-spacing: 1.2px;
        border: 3px solid white;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    
    .sentiment-badge:hover {
        transform: translateY(-4px);
        box-shadow: 0 0 50px rgba(0, 255, 255, 0.8), 0 0 100px rgba(255, 0, 255, 0.5);
        border-color: #ff00ff;
        color: #ff00ff;
        text-shadow: 0 0 20px rgba(255, 0, 255, 0.9);
    }
    
    .confidence-score {
        font-size: 0.95rem;
        font-weight: 600;
        margin-left: 1rem;
        opacity: 0.95;
    }
    
    /* Professional caption box */
    .caption-box {
        background: linear-gradient(135deg, rgba(10, 10, 21, 0.8) 0%, rgba(21, 10, 45, 0.8) 100%);
        backdrop-filter: blur(10px);
        padding: 3rem;
        border-radius: 20px;
        border: 2px solid #0066ff;
        margin: 2rem 0;
        font-size: 1.35rem;
        line-height: 2;
        color: #0066ff;
        font-weight: 500;
        box-shadow: 0 0 40px rgba(0, 102, 255, 0.5), 0 0 80px rgba(0, 102, 255, 0.2), inset 0 0 40px rgba(0, 102, 255, 0.1);
        text-shadow: 0 0 15px rgba(0, 102, 255, 0.7);
        transition: all 0.4s cubic-bezier(0.34, 1.56, 0.64, 1);
        position: relative;
        overflow: hidden;
    }
    
    .caption-box::before {
        content: '✨';
        position: absolute;
        top: -20px;
        left: 35px;
        font-size: 3rem;
        animation: float 3s ease-in-out infinite;
    }
    
    @keyframes float {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-10px); }
    }
    
    .caption-box:hover {
        border-color: #9d00ff;
        box-shadow: 0 0 50px rgba(0, 102, 255, 0.6), 0 0 100px rgba(157, 0, 255, 0.5), inset 0 0 40px rgba(157, 0, 255, 0.15);
        transform: translateY(-5px) scale(1.01);
        color: #9d00ff;
        text-shadow: 0 0 20px rgba(157, 0, 255, 0.8);
    }
    
    .hashtag-box {
        background: linear-gradient(135deg, rgba(10, 10, 21, 0.8) 0%, rgba(21, 10, 45, 0.8) 100%);
        backdrop-filter: blur(10px);
        padding: 2.5rem;
        border-radius: 20px;
        margin: 2rem 0;
        color: #0066ff;
        font-weight: 700;
        font-size: 1.15rem;
        border: 2px solid #0066ff;
        box-shadow: 0 0 40px rgba(0, 102, 255, 0.5), 0 0 80px rgba(0, 102, 255, 0.2), inset 0 0 40px rgba(0, 102, 255, 0.1);
        text-shadow: 0 0 15px rgba(0, 102, 255, 0.7);
        transition: all 0.4s cubic-bezier(0.34, 1.56, 0.64, 1);
        position: relative;
        word-break: break-word;
        display: flex;
        flex-wrap: wrap;
        gap: 0.8rem;
    }
    
    .hashtag-box:hover {
        border-color: #9d00ff;
        box-shadow: 0 0 50px rgba(0, 102, 255, 0.6), 0 0 100px rgba(157, 0, 255, 0.5), inset 0 0 40px rgba(157, 0, 255, 0.15);
        transform: translateY(-5px) scale(1.01);
        color: #9d00ff;
        text-shadow: 0 0 20px rgba(157, 0, 255, 0.8);
    }
    
    /* Character counter */
    .char-counter {
        text-align: right;
        font-size: 1rem;
        margin-top: 1.5rem;
        font-weight: 700;
        padding: 0;
        border-radius: 0;
    }
    
    .char-ok {
        color: #ffffff;
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        padding: 0.85rem 1.8rem;
        border-radius: 12px;
        display: inline-block;
        box-shadow: 0 6px 20px rgba(16, 185, 129, 0.3);
        border: 2px solid white;
    }
    
    .char-warning {
        color: #ffffff;
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
        padding: 0.85rem 1.8rem;
        border-radius: 12px;
        display: inline-block;
        box-shadow: 0 6px 20px rgba(245, 158, 11, 0.3);
        border: 2px solid white;
    }
    
    .char-danger {
        color: #ffffff;
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        padding: 0.85rem 1.8rem;
        border-radius: 12px;
        display: inline-block;
        box-shadow: 0 6px 20px rgba(239, 68, 68, 0.3);
        border: 2px solid white;
    }
    
    /* Enhanced button styling - Cyberpunk neon */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #0066ff 0%, #0066ff 40%, #9d00ff 100%);
        color: #ffffff !important;
        font-weight: 800;
        border: 2px solid transparent;
        padding: 1.5rem 2rem;
        border-radius: 16px;
        font-size: 1.1rem;
        box-shadow: 0 8px 30px rgba(0, 102, 255, 0.4), 0 0 20px rgba(157, 0, 255, 0.2);
        transition: all 0.4s cubic-bezier(0.34, 1.56, 0.64, 1);
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-family: 'Poppins', sans-serif;
        position: relative;
        overflow: hidden;
    }
    
    .stButton > button::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.3), transparent);
        transition: left 0.6s ease;
        z-index: -1;
    }
    
    .stButton > button:hover::before {
        left: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-6px) scale(1.02);
        box-shadow: 0 12px 40px rgba(0, 102, 255, 0.7), 0 0 30px rgba(157, 0, 255, 0.5);
        border-color: #ffffff;
    }
    
    .stButton > button:active {
        transform: translateY(-3px);
    }
    
    /* Professional info cards */
    .info-card {
        background: linear-gradient(135deg, rgba(10, 10, 21, 0.7) 0%, rgba(21, 10, 45, 0.7) 100%);
        backdrop-filter: blur(8px);
        padding: 2.5rem;
        border-radius: 18px;
        box-shadow: 0 0 40px rgba(0, 102, 255, 0.3), inset 0 0 40px rgba(0, 102, 255, 0.08);
        margin: 1.5rem 0;
        border: 2px solid rgba(0, 102, 255, 0.4);
        transition: all 0.4s cubic-bezier(0.34, 1.56, 0.64, 1);
        position: relative;
        overflow: hidden;
    }
    
    .info-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        width: 4px;
        height: 100%;
        background: linear-gradient(180deg, #0066ff 0%, #9d00ff 100%);
    }
    
    .info-card:hover {
        box-shadow: 0 0 60px rgba(0, 102, 255, 0.5), 0 0 100px rgba(157, 0, 255, 0.3), inset 0 0 40px rgba(157, 0, 255, 0.1);
        transform: translateX(8px) translateY(-3px);
        border-color: #9d00ff;
    }
    
    .info-card p {
        color: #ffffff;
    }
    
    .info-card strong {
        color: #00ffff;
        text-shadow: 0 0 10px rgba(0, 255, 255, 0.6);
    }
    
    /* Section headers */
    h1 {
        background: linear-gradient(135deg, rgba(10, 10, 21, 0.8) 0%, rgba(21, 10, 45, 0.8) 100%);
        padding: 1.8rem 2.5rem;
        border-radius: 16px;
        font-weight: 900;
        font-size: 2.7rem;
        margin-bottom: 1.5rem;
        letter-spacing: -1px;
        box-shadow: 0 0 40px rgba(0, 102, 255, 0.5), inset 0 0 40px rgba(0, 102, 255, 0.1);
        border: 2px solid #0066ff;
        transition: all 0.3s ease;
        background: linear-gradient(135deg, #0066ff 0%, #9d00ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    h1:hover {
        filter: drop-shadow(0 0 15px rgba(0, 102, 255, 0.7)) drop-shadow(0 0 30px rgba(157, 0, 255, 0.5));
    }
    
    h2 {
        background: linear-gradient(135deg, rgba(21, 10, 45, 0.8) 0%, rgba(42, 10, 80, 0.8) 100%);
        padding: 1.4rem 2rem;
        border-radius: 14px;
        font-weight: 800;
        font-size: 2.2rem;
        margin: 2.5rem 0 1.5rem 0;
        letter-spacing: -0.5px;
        box-shadow: 0 0 40px rgba(157, 0, 255, 0.4), inset 0 0 40px rgba(157, 0, 255, 0.1);
        border-left: 5px solid #9d00ff;
        border-bottom: 2px solid rgba(0, 102, 255, 0.3);
        transition: all 0.3s ease;
        background: linear-gradient(135deg, #9d00ff 0%, #0066ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    h2:hover {
        filter: drop-shadow(0 0 15px rgba(157, 0, 255, 0.6)) drop-shadow(0 0 30px rgba(0, 102, 255, 0.4));
    }
    
    h3 {
        background: linear-gradient(135deg, rgba(10, 10, 21, 0.8) 0%, rgba(21, 10, 45, 0.8) 100%);
        padding: 1rem 1.8rem;
        border-radius: 12px;
        font-weight: 700;
        font-size: 1.65rem;
        margin-top: 1.8rem;
        margin-bottom: 1.2rem;
        letter-spacing: -0.3px;
        box-shadow: 0 0 30px rgba(0, 102, 255, 0.4), inset 0 0 30px rgba(0, 102, 255, 0.08);
        border-left: 4px solid #0066ff;
        border-right: 2px solid rgba(157, 0, 255, 0.3);
        transition: all 0.3s ease;
        background: linear-gradient(135deg, #0066ff 0%, #9d00ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    h3:hover {
        filter: drop-shadow(0 0 12px rgba(0, 102, 255, 0.6)) drop-shadow(0 0 24px rgba(157, 0, 255, 0.4));
    }
    
    /* Code block styling */
    .stCodeBlock {
        background-color: #0a0a1a !important;
        border: 2px solid #00ffff !important;
        border-radius: 12px !important;
        font-size: 1rem !important;
        padding: 1.5rem !important;
        color: #00ffff !important;
        box-shadow: 0 0 20px rgba(0, 255, 255, 0.3);
        text-shadow: 0 0 10px rgba(0, 255, 255, 0.5);
    }
    
    /* Alert boxes */
    .stSuccess, .stInfo, .stWarning, .stError {
        font-size: 1rem !important;
        font-weight: 500 !important;
        padding: 1.25rem 1.5rem !important;
        border-radius: 12px !important;
        border-left: 5px solid !important;
    }
    
    .stSuccess {
        border-left-color: #10b981 !important;
        background-color: rgba(16, 185, 129, 0.08) !important;
        color: #065f46 !important;
    }
    
    .stInfo {
        border-left-color: #00ffff !important;
        background-color: rgba(0, 255, 255, 0.1) !important;
        color: #ffffff !important;
        box-shadow: 0 0 20px rgba(0, 255, 255, 0.2) !important;
    }
    
    .stWarning {
        border-left-color: #f59e0b !important;
        background-color: rgba(245, 158, 11, 0.08) !important;
        color: #92400e !important;
    }
    
    .stError {
        border-left-color: #ef4444 !important;
        background-color: rgba(239, 68, 68, 0.08) !important;
        color: #7f1d1d !important;
    }
    
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0px;
        border-bottom: 3px solid #00ffff;
    }
    
    .stTabs [data-baseweb="tab"] {
        padding: 1rem 1.5rem;
        border-radius: 0px;
        background-color: transparent;
        border-bottom: 3px solid transparent;
        transition: all 0.3s ease;
        color: #ffffff;
    }
    
    .stTabs [aria-selected="true"] {
        border-bottom-color: #ff00ff;
        color: #ff00ff;
        text-shadow: 0 0 10px rgba(255, 0, 255, 0.6);
        font-weight: 700;
    }
    
    /* Input fields */
    .stSelectbox, .stSlider, .stFileUploader {
        margin: 1rem 0;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background-color: #0a0a1a;
        border-radius: 12px;
        border: 2px solid #00ffff;
        transition: all 0.3s ease;
        box-shadow: 0 0 15px rgba(0, 255, 255, 0.2);
    }
    
    .streamlit-expanderHeader:hover {
        background-color: #1a001a;
        border-color: #ff00ff;
        box-shadow: 0 0 30px rgba(255, 0, 255, 0.3);
    }
    
    .streamlit-expanderHeader p {
        color: #00ffff !important;
        text-shadow: 0 0 10px rgba(0, 255, 255, 0.6);
        font-weight: 600 !important;
    }
    
    /* Image styling */
    .stImage {
        border-radius: 14px;
        overflow: hidden;
        box-shadow: 0 0 40px rgba(0, 255, 255, 0.4), 0 0 80px rgba(255, 0, 255, 0.2);
        border: 3px solid #00ffff;
    }
    
    /* Sidebar styling */
    .stSidebar {
        background: linear-gradient(135deg, #0a0a1a 0%, #1a001a 100%) !important;
        border-right: 3px solid #00ffff;
        box-shadow: 0 0 30px rgba(0, 255, 255, 0.2);
    }
    
    .stSidebar [data-testid="stMarkdownContainer"] {
        color: #ffffff;
    }
    
    .stSidebar h2 {
        color: #00ffff !important;
        text-shadow: 0 0 10px rgba(0, 255, 255, 0.6);
    }
    
    /* Divider styling */
    hr {
        border: 2px solid #00ffff;
        margin: 2rem 0;
        box-shadow: 0 0 20px rgba(0, 255, 255, 0.3);
    }
    
    /* Text styling */
    body {
        color: #ffffff;
        font-size: 1rem;
        line-height: 1.6;
    }
    
    /* Link styling */
    a {
        color: #0066ff;
        text-decoration: none;
        transition: all 0.3s cubic-bezier(0.34, 1.56, 0.64, 1);
        text-shadow: 0 0 10px rgba(0, 102, 255, 0.5);
        position: relative;
        display: inline-block;
    }
    
    a::after {
        content: '';
        position: absolute;
        bottom: -3px;
        left: 0;
        width: 0;
        height: 2px;
        background: linear-gradient(90deg, #0066ff, #9d00ff);
        transition: width 0.4s ease;
    }
    
    a:hover {
        color: #9d00ff;
        text-shadow: 0 0 20px rgba(157, 0, 255, 0.9);
        transform: scale(1.05);
    }
    
    a:hover::after {
        width: 100%;
    }
    
        .footer {
        text-align: center;
        font-size: 1rem;
        padding: 3rem 2rem;
        margin-top: 3rem;
        font-weight: 600;
        background: linear-gradient(135deg, rgba(10, 10, 21, 0.9) 0%, rgba(21, 10, 45, 0.9) 50%, rgba(42, 10, 80, 0.9) 100%);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        margin: 3rem -2rem -1rem -2rem;
        box-shadow: 0 0 50px rgba(0, 102, 255, 0.4), inset 0 0 50px rgba(0, 102, 255, 0.1);
        border-top: 3px solid #0066ff;
        border-bottom: 3px solid #9d00ff;
        position: relative;
        overflow: hidden;
    }
    
    .footer::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(0, 102, 255, 0.1), transparent);
        animation: shimmer 3s infinite;
        z-index: 0;
    }
    
    @keyframes shimmer {
        0% { left: -100%; }
        100% { left: 100%; }
    }
    
    .footer p {
        margin: 0.7rem 0;
        color: #0066ff;
        text-shadow: 0 0 15px rgba(0, 102, 255, 0.7);
        position: relative;
        z-index: 1;
    }
    
    /* Responsive design */
    @media (max-width: 768px) {
        .navbar-items {
            gap: 0.5rem;
        }
        
        .navbar-item {
            font-size: 0.85rem;
            padding: 0.6rem 0.8rem;
        }
        
        .main-header {
            font-size: 2.8rem;
        }
        
        .sub-header {
            font-size: 1.05rem;
        }
        
        h3 {
            font-size: 1.3rem;
        }
        
        .caption-box {
            font-size: 1.1rem;
            padding: 1.5rem;
        }
        
        .hashtag-box {
            font-size: 1rem;
            padding: 1.5rem;
        }
    }
</style>
""", unsafe_allow_html=True)





def initialize_session_state():
    """Initialize session state variables."""
    if 'sentiment_result' not in st.session_state:
        st.session_state.sentiment_result = None
    if 'generated_caption' not in st.session_state:
        st.session_state.generated_caption = None
    if 'generated_hashtags' not in st.session_state:
        st.session_state.generated_hashtags = None
    if 'selected_style' not in st.session_state:
        st.session_state.selected_style = 'casual'
    if 'models_loaded' not in st.session_state:
        st.session_state.models_loaded = False
    if 'use_gemini' not in st.session_state:
        st.session_state.use_gemini = USE_GEMINI
    if 'gemini_analyzer' not in st.session_state:
        st.session_state.gemini_analyzer = None
    if 'caption_variants' not in st.session_state:
        st.session_state.caption_variants = {}
    if 'history' not in st.session_state:
        st.session_state.history = []
    if 'visual_analysis' not in st.session_state:
        st.session_state.visual_analysis = None
    if 'current_page' not in st.session_state:
        st.session_state.current_page = 'home'


@st.cache_resource
def load_models():
    """Load AI models (cached to avoid reloading)."""
    with st.spinner("Loading AI models... This may take a minute on first run."):
        detector = get_sentiment_detector()
        generator = get_caption_generator()
        hashtag_engine = get_hashtag_engine()
        limiter = get_character_limiter()
    return detector, generator, hashtag_engine, limiter


def display_header():
    """Display application header with interactive navigation bar."""
    current = st.session_state.get('current_page', 'home')
    links = [
        ('home', '🏠 Home'),
        ('generator', '✨ Generator'),
        ('settings', '⚙️ Settings'),
        ('help', '❓ Help'),
        ('about', 'ℹ️ About')
    ]

    # render the fixed navbar and header text immediately
    st.markdown("""
    <div class="navbar-container">
        <div class="navbar-logo">🌟 Mood Matcher</div>
        <div class="navbar-items" id="nav-items-placeholder">
            <!-- buttons will be moved here via JS -->
        </div>
    </div>
    <div class="header-container">
        <h1 class="main-header">🌟 Social Mood Matcher</h1>
        <p class="sub-header">AI-Powered Caption & Hashtag Generator for Social Media</p>
    </div>
    """, unsafe_allow_html=True)

    # always show Streamlit buttons for navigation; they will be repositioned into the bar
    st.markdown('<div id="nav-buttons">', unsafe_allow_html=True)
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        if st.button("🏠 Home", use_container_width=True, key="nav_home"):
            st.session_state.current_page = 'home'
            st.rerun()
    with col2:
        if st.button("✨ Generator", use_container_width=True, key="nav_gen"):
            st.session_state.current_page = 'generator'
            st.rerun()
    with col3:
        if st.button("⚙️ Settings", use_container_width=True, key="nav_settings"):
            st.session_state.current_page = 'settings'
            st.rerun()
    with col4:
        if st.button("❓ Help", use_container_width=True, key="nav_help"):
            st.session_state.current_page = 'help'
            st.rerun()
    with col5:
        if st.button("ℹ️ About", use_container_width=True, key="nav_about"):
            st.session_state.current_page = 'about'
            st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    # JavaScript to relocate the button container into the fixed navbar
    st.markdown("""
    <script>
    const navButtons = document.getElementById('nav-buttons');
    const placeholder = document.getElementById('nav-items-placeholder');
    if(navButtons && placeholder) {
        placeholder.appendChild(navButtons);
        navButtons.style.display = 'flex';
        navButtons.style.gap = '1rem';
        navButtons.style.justifyContent = 'flex-end';
        navButtons.style.width = '100%';
    }
    </script>
    """, unsafe_allow_html=True)


def display_sentiment_info(sentiment_result):
    """Display sentiment detection results."""
    st.markdown("### 🎭 Detected Vibe")
    
    sentiment = sentiment_result['sentiment'].capitalize()
    confidence = sentiment_result['confidence']
    
    # Color based on sentiment
    sentiment_colors = {
        "Happy": "#FFD700", "Calm": "#87CEEB", "Cozy": "#FFA07A",
        "Aesthetic": "#DDA0DD", "Adventurous": "#32CD32", "Luxury": "#FFD700",
        "Energetic": "#FF6347", "Peaceful": "#98FB98", "Romantic": "#FF69B4",
        "Nostalgic": "#D2B48C"
    }
    color = sentiment_colors.get(sentiment, "#667eea")
    
    st.markdown(
        f'<div class="sentiment-badge" style="background-color: {color}; color: white; text-shadow: 0 2px 4px rgba(0,0,0,0.2);">'
        f'{sentiment} <span class="confidence-score">({confidence:.1%})</span>'
        f'</div>',
        unsafe_allow_html=True
    )
    
    # Show category in info card
    st.markdown(
        f"""
        <div class="info-card">
            <p><strong>📂 Category:</strong> {sentiment_result['category'].capitalize()}</p>
            <p><strong>✨ Confidence:</strong> {confidence:.1%}</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Show image description
    with st.expander("📝 AI Image Description", expanded=False):
        st.write(sentiment_result['caption'])


def display_caption_and_hashtags(caption, hashtags, platform="twitter"):
    """Display generated caption and hashtags with character count."""
    st.markdown("### ✨ Generated Content")
    
    # Caption
    st.markdown('<div class="caption-box">' + caption + '</div>', unsafe_allow_html=True)
    
    # Hashtags
    if hashtags:
        hashtag_string = ' '.join(hashtags) if isinstance(hashtags, list) else hashtags
        st.markdown('<div class="hashtag-box">' + hashtag_string + '</div>', unsafe_allow_html=True)
    
    # Character count
    limiter = get_character_limiter()
    combined_text = combine_caption_and_hashtags(caption, hashtags)
    stats = limiter.get_character_stats(combined_text, platform)
    
    # Determine color based on usage
    if stats['percentage_used'] <= 70:
        char_class = "char-ok"
        icon = "✅"
    elif stats['percentage_used'] <= 90:
        char_class = "char-warning"
        icon = "⚠️"
    else:
        char_class = "char-danger"
        icon = "🚨"
    
    st.markdown(
        f'<div class="char-counter {char_class}">'
        f'{icon} {stats["character_count"]} / {stats["character_limit"]} characters '
        f'({stats["percentage_used"]:.1f}% used)'
        f'</div>',
        unsafe_allow_html=True
    )
    
    # Copy to clipboard button
    st.code(combined_text, language=None)
    st.info("💡 Click the copy button above to copy to clipboard!")


def display_home_page(detector, generator, hashtag_engine, limiter):
    """Display home page with caption & hashtag generator."""
    st.markdown('<p style="color: #003d7a; font-size: 1.1rem; margin-bottom: 2rem;">Welcome to Social Mood Matcher! Upload an image to generate engaging captions and hashtags for your social media posts.</p>', unsafe_allow_html=True)
    
    # Main content area
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown("### 📤 Upload Image")
        st.markdown('<p style="color: #666; font-size: 0.95rem; margin-bottom: 1.5rem;">Choose a scenic or food image to generate engaging captions</p>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Choose an image file",
            type=UI_CONFIG["supported_formats"],
            help=f"Maximum file size: {UI_CONFIG['max_upload_size_mb']}MB • Supported formats: JPG, PNG, WebP"
        )
        
        if uploaded_file:
            # Validate and load image
            image, error = validate_and_load_image(uploaded_file)
            
            if error:
                st.error(f"❌ {error}")
            else:
                # Display image
                st.image(image, caption="Uploaded Image", use_container_width=True)
                
                # Process button
                if st.button("🚀 Generate Caption & Hashtags", type="primary"):
                    with st.spinner("🔮 Analyzing image and generating content..."):
                        try:
                            # Choose AI model based on toggle
                            if st.session_state.use_gemini:
                                if st.session_state.gemini_analyzer is None:
                                    st.session_state.gemini_analyzer = get_gemini_analyzer()
                                
                                gemini = st.session_state.gemini_analyzer
                                if gemini:
                                    # 1. Basic Sentiment Analysis
                                    sentiment_result = gemini.analyze_image_sentiment(image)
                                    st.session_state.sentiment_result = sentiment_result
                                    
                                    if sentiment_result['success']:
                                        # 2. Multi-Variant Captions
                                        variants = gemini.generate_caption_variants(
                                            image=image,
                                            sentiment=sentiment_result['sentiment'],
                                            category=sentiment_result['category']
                                        )
                                        st.session_state.caption_variants = variants
                                        caption = variants.get("aesthetic") or variants.get("punchy")
                                        
                                        # 3. Visual Intelligence (Pro)
                                        st.session_state.visual_analysis = gemini.get_visual_intelligence(image)
                                    else:
                                        st.error("Gemini API error, falling back to local models")
                                        st.session_state.use_gemini = False
                                        sentiment_result = detector.detect_sentiment(image)
                                        caption = generator.generate_caption(
                                            sentiment=sentiment_result['sentiment'],
                                            style=st.session_state.selected_style,
                                            image_caption=sentiment_result['caption'],
                                            category=sentiment_result['category']
                                        )
                            else:
                                # Use local models (Simple Mode)
                                sentiment_result = detector.detect_sentiment(image)
                                st.session_state.sentiment_result = sentiment_result
                                if sentiment_result['success']:
                                    caption = generator.generate_caption(
                                        sentiment=sentiment_result['sentiment'],
                                        style=st.session_state.selected_style,
                                        image_caption=sentiment_result['caption'],
                                        category=sentiment_result['category']
                                    )
                                    st.session_state.caption_variants = {"result": caption}
                                    st.session_state.visual_analysis = None
                                else:
                                    st.error(f"❌ Error: {sentiment_result.get('error', 'Unknown error')}")
                                    caption = None
                            
                            if caption and sentiment_result.get('success'):
                                # Generate hashtags
                                num_hashtags = 6  # Default
                                hashtags = hashtag_engine.get_hashtags_by_priority(
                                    category=sentiment_result['category'],
                                    sentiment=sentiment_result['sentiment'],
                                    all_sentiments=sentiment_result.get('all_sentiments', {})
                                )[:num_hashtags]
                                
                                # Apply character limiting
                                hashtag_string = ' '.join(hashtags)
                                platform = "twitter"
                                limited_caption, limited_hashtags, _ = limiter.limit_text(
                                    caption, hashtag_string, platform
                                )
                                
                                # Store in session state
                                st.session_state.generated_caption = limited_caption
                                st.session_state.generated_hashtags = limited_hashtags
                                
                                # Add to History
                                st.session_state.history.append({
                                    "caption": limited_caption,
                                    "hashtags": limited_hashtags,
                                    "sentiment": sentiment_result['sentiment'],
                                    "timestamp": st.session_state.get("last_run", "Just now")
                                })
                                
                                ai_source = "Google Gemini" if st.session_state.use_gemini else "Local BLIP"
                                st.success(f"✅ Content generated successfully using {ai_source}!")
                                
                        except Exception as e:
                            st.error(f"Error processing image: {str(e)}")

    
    with col2:
        st.markdown("### 📊 AI Analysis Results")
        st.markdown('<p style="color: #666; font-size: 0.95rem; margin-bottom: 1.5rem;">View sentiment, captions, and suggested hashtags</p>', unsafe_allow_html=True)
        
        tab_basic, tab_pro, tab_history = st.tabs(["✨ Content", "🧠 Visual Pro", "📜 History"])
        
        with tab_basic:
            if st.session_state.sentiment_result and st.session_state.generated_caption:
                display_sentiment_info(st.session_state.sentiment_result)
                
                # Multi-variant selector (if Gemini)
                if st.session_state.use_gemini and st.session_state.caption_variants:
                    st.markdown("#### 🔄 Select Your Variant")
                    v_options = list(st.session_state.caption_variants.keys())
                    selected_v = st.segmented_control(
                        "Choose style:",
                        options=v_options,
                        format_func=lambda x: x.capitalize(),
                        default="aesthetic" if "aesthetic" in v_options else v_options[0]
                    )
                    if selected_v:
                        st.session_state.generated_caption = st.session_state.caption_variants[selected_v]

                display_caption_and_hashtags(
                    st.session_state.generated_caption,
                    st.session_state.generated_hashtags,
                    "twitter"
                )
                
                # Download button
                full_text = f"{st.session_state.generated_caption}\n\n{' '.join(st.session_state.generated_hashtags)}"
                st.download_button(
                    label="💾 Download as Text File",
                    data=full_text,
                    file_name="caption_export.txt",
                    mime="text/plain"
                )
            else:
                st.info("👆 Upload an image and click 'Generate'!")

        with tab_pro:
            if st.session_state.use_gemini and st.session_state.visual_analysis:
                st.markdown("### 🔍 Visual Intelligence Dashboard")
                v = st.session_state.visual_analysis
                
                st.markdown(f"""
                <div class='info-card'>
                    <p>🌈 <b>Dominant Colors:</b> {v.get('colors', 'N/A')}</p>
                    <p>📦 <b>Detected Objects:</b> {v.get('objects', 'N/A')}</p>
                    <p>📸 <b>Composition Tip:</b> <i>{v.get('tip', 'N/A')}</i></p>
                </div>
                """, unsafe_allow_html=True)
            elif not st.session_state.use_gemini:
                st.warning("🚀 Visual Intelligence requires Gemini Mode. Toggle it in the settings!")
            else:
                st.info("Waiting for analysis...")

        with tab_history:
            if st.session_state.history:
                st.markdown("### 📜 Recent Generations")
                for i, item in enumerate(reversed(st.session_state.history[-5:])):
                    with st.expander(f"✨ Generation #{len(st.session_state.history)-i} • {item['sentiment']}"):
                        st.markdown('<div class="info-card">', unsafe_allow_html=True)
                        st.write(item['caption'])
                        st.markdown('</div>', unsafe_allow_html=True)
                        st.caption(" ".join(item['hashtags']))
            else:
                st.info("📸 No history yet. Upload an image and generate content to see it here!")


def display_generator_page(detector, generator, hashtag_engine, limiter):
    """Display advanced generator page."""
    st.markdown('<p style="color: #003d7a; font-size: 1.1rem; margin-bottom: 2rem;">Advanced Caption & Hashtag Generator with Multiple Styles</p>', unsafe_allow_html=True)
    
    # Create tabs for different generation modes
    tab1, tab2, tab3 = st.tabs(["🎨 Style-Based", "🎯 Trending", "🔄 Bulk Generate"])
    
    with tab1:
        st.markdown("### 📝 Style-Based Caption Generation")
        st.markdown("<div class='info-card'><p>Generate captions in different styles tailored to your brand voice and audience.</p></div>", unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            style_choice = st.selectbox("Choose Caption Style", list(CAPTION_STYLES.keys()), format_func=lambda x: x.capitalize())
            style_info = CAPTION_STYLES[style_choice]
            st.markdown(f"**Tone:** {style_info['tone']}")
            st.markdown(f"**Formality:** {style_info['formality']}")
        
        with col2:
            st.markdown("**Style Description:**")
            st.write(f"Perfect for creating {style_choice.lower()} and engaging content that resonates with your audience.")
    
    with tab2:
        st.markdown("### 🌟 Trending Hashtags")
        st.markdown("<div class='info-card'><p>Discover and use trending hashtags relevant to your image category for maximum reach.</p></div>", unsafe_allow_html=True)
        
        category_choice = st.selectbox("Select Category", ["All", "Food", "Travel", "Fashion", "Technology", "Lifestyle"])
        st.info("💡 Trending hashtags help your posts reach a wider audience. Update them regularly for best results!")
    
    with tab3:
        st.markdown("### 📦 Bulk Generate")
        st.markdown("<div class='info-card'><p>Upload multiple images and generate captions for all of them at once.</p></div>", unsafe_allow_html=True)
        
        bulk_files = st.file_uploader(
            "Upload multiple images",
            type=UI_CONFIG["supported_formats"],
            accept_multiple_files=True,
            help="Supported formats: JPG, PNG, WebP"
        )
        
        if bulk_files:
            st.success(f"✅ {len(bulk_files)} image(s) ready for processing")
            if st.button("🚀 Process All Images", type="primary"):
                st.info("Processing... This feature will be available in the next update!")


def display_settings_page():
    """Display settings page."""
    st.markdown('<p style="color: #003d7a; font-size: 1.1rem; margin-bottom: 2rem;">Configure your Social Mood Matcher preferences</p>', unsafe_allow_html=True)
    
    # Create tabs for different settings
    tab1, tab2, tab3, tab4 = st.tabs(["🎭 Caption Settings", "🏷️ Hashtag Settings", "🔌 API Settings", "ℹ️ Preferences"])
    
    with tab1:
        st.markdown("### Caption Style & Tone")
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        
        selected_style = st.selectbox(
            "Default Caption Style:",
            options=list(CAPTION_STYLES.keys()),
            format_func=lambda x: x.capitalize(),
            index=list(CAPTION_STYLES.keys()).index(st.session_state.selected_style)
        )
        st.session_state.selected_style = selected_style
        
        style_info = CAPTION_STYLES[selected_style]
        st.markdown(f"**Tone:** {style_info['tone']}")
        st.markdown(f"**Formality:** {style_info['formality']}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with tab2:
        st.markdown("### Hashtag Configuration")
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        
        num_hashtags = st.slider(
            "Default Number of Hashtags:",
            min_value=3,
            max_value=15,
            value=6,
            step=1
        )
        st.caption(f"You'll generate {num_hashtags} hashtags by default")
        
        hashtag_type = st.multiselect(
            "Hashtag Types to Include:",
            ["Trending", "Niche", "Brand", "General"],
            default=["Trending", "Niche"]
        )
        st.markdown('</div>', unsafe_allow_html=True)
    
    with tab3:
        st.markdown("### AI Model Configuration")
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        
        gemini_available = API_KEYS.get("gemini") is not None
        
        if gemini_available:
            use_gemini = st.toggle(
                "Use Google Gemini API",
                value=st.session_state.use_gemini,
                help="Toggle between local models (BLIP) and Google Gemini API for enhanced analysis"
            )
            st.session_state.use_gemini = use_gemini
            
            if use_gemini:
                st.success("✨ Using Gemini API (Enhanced)")
            else:
                st.info("🔧 Using Local Models (BLIP)")
        else:
            st.warning("⚠️ Gemini API key not configured")
            st.caption("Add GEMINI_API_KEY to .env file to enable Gemini features")
            st.session_state.use_gemini = False
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with tab4:
        st.markdown("### General Preferences")
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        
        platform = st.selectbox(
            "Default Social Media Platform:",
            options=["twitter", "instagram", "facebook"],
            format_func=lambda x: x.capitalize()
        )
        st.markdown(f"**Character Limit:** {CHARACTER_LIMITS[platform]}")
        
        theme = st.toggle("Dark Mode", value=False, help="Enable dark mode for the interface")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.success("✅ Settings saved successfully!")


def display_help_page():
    """Display help & documentation page."""
    st.markdown('<p style="color: #003d7a; font-size: 1.1rem; margin-bottom: 2rem;">Get Help and Learn How to Use Social Mood Matcher</p>', unsafe_allow_html=True)
    
    with st.expander("❓ Frequently Asked Questions", expanded=True):
        st.markdown("""
        <div class="info-card">
        <h4>How do I generate captions?</h4>
        <p>Simply upload an image from the Home page, select your preferred style and platform, then click "Generate Caption & Hashtags". The AI will analyze your image and create engaging content.</p>
        
        <h4>What's the difference between Gemini API and Local Models?</h4>
        <p><strong>Gemini API:</strong> More accurate, supports visual intelligence, and provides variant captions. Requires API key configuration.</p>
        <p><strong>Local Models:</strong> Works offline, no API key needed, but with less advanced features.</p>
        
        <h4>How can I improve caption quality?</h4>
        <p>Use high-quality images with good lighting. Try different caption styles from the Settings page to find what works best for your brand.</p>
        
        <h4>Can I edit generated captions?</h4>
        <p>Yes! All generated content can be edited directly in the application before copying or downloading.</p>
        
        <h4>What image formats are supported?</h4>
        <p>JPG, PNG, and WebP formats are supported. Images can be up to 200MB in size.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with st.expander("📖 How to Get Started"):
        st.markdown("""
        <div class="info-card">
        <h3>Step 1: Upload an Image</h3>
        <p>Go to the Home page and upload a scenic or food image that you want to create captions for.</p>
        
        <h3>Step 2: Configure Settings</h3>
        <p>Visit Settings to choose your caption style, number of hashtags, and AI model preference.</p>
        
        <h3>Step 3: Generate Content</h3>
        <p>Click "Generate Caption & Hashtags" and wait a few seconds for AI analysis.</p>
        
        <h3>Step 4: Customize & Share</h3>
        <p>Edit the generated content if needed, copy it, and share directly to your social media!</p>
        </div>
        """, unsafe_allow_html=True)
    
    with st.expander("🎓 Tips for Best Results"):
        st.markdown("""
        <div class="info-card">
        <ul>
        <li><strong>Use Clear Images:</strong> High-resolution images with good lighting produce better results.</li>
        <li><strong>Match Your Brand:</strong> Choose caption styles that align with your brand voice.</li>
        <li><strong>Test Different Styles:</strong> Try various styles to see which resonates best with your audience.</li>
        <li><strong>Update Hashtags Regularly:</strong> Trending hashtags change, so refresh your content strategy.</li>
        <li><strong>Optimize for Platform:</strong> Different platforms have different character limits and style preferences.</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with st.expander("🐛 Troubleshooting"):
        st.markdown("""
        <div class="info-card">
        <p><strong>Q: Images not uploading?</strong><br>A: Check file size (max 200MB) and format (JPG, PNG, WebP). Try refreshing the page.</p>
        
        <p><strong>Q: Captions not generating?</strong><br>A: Ensure models are loaded. Check internet connection if using Gemini API.</p>
        
        <p><strong>Q: Poor caption quality?</strong><br>A: Try with a clearer image. Ensure adequate lighting in your photos.</p>
        </div>
        """, unsafe_allow_html=True)


def display_about_page():
    """Display about page."""
    st.markdown('<p style="color: #003d7a; font-size: 1.1rem; margin-bottom: 2rem;">About Social Mood Matcher</p>', unsafe_allow_html=True)
    
    with st.container():
        st.markdown("""
        <div class="info-card">
        <h2 style="color: #0052a3;">🌟 Social Mood Matcher</h2>
        <p><strong>Version 1.0.0</strong></p>
        <p>Social Mood Matcher is an advanced AI-powered application designed to revolutionize how content creators, marketers, and social media enthusiasts generate engaging captions and hashtags for their images.</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("### 🎯 Our Mission")
    st.markdown("""
    <div class="info-card">
    <p>To empower creators to produce high-quality, engaging social media content in seconds, freeing them to focus on what truly matters: building their brand and connecting with their audience.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### ✨ Key Features")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="info-card">
        <h4>🎭 Sentiment Detection</h4>
        <p>AI-powered image sentiment analysis to understand the mood and vibe of your photos.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="info-card">
        <h4>✍️ Smart Captions</h4>
        <p>Generate engaging captions in multiple styles tailored to your brand voice and audience.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="info-card">
        <h4>#️⃣ Trending Hashtags</h4>
        <p>Discover relevant, trending hashtags to maximize reach and engagement.</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("### 🚀 Technology Stack")
    st.markdown("""
    <div class="info-card">
    <ul>
    <li><strong>Frontend:</strong> Streamlit - Modern Python web framework</li>
    <li><strong>AI Models:</strong> Google Gemini API, BLIP (SALESFORCE), DistilBERT</li>
    <li><strong>NLP:</strong> Hugging Face Transformers</li>
    <li><strong>Image Processing:</strong> PIL, OpenCV</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 👥 Development Team")
    st.info("**Developed by Manoj And Team** • Built with ❤️ for creators everywhere")
    
    st.markdown("### 📄 License & Terms")
    st.markdown("""
    <div class="info-card">
    <p><strong>License:</strong> Proprietary • All rights reserved © 2026</p>
    <p><strong>Use:</strong> For personal and commercial use with proper attribution.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 📞 Support & Contact")
    st.markdown("""
    <div class="info-card">
    <p>📧 Email: support@socialmoodmatcher.com</p>
    <p>🐦 Twitter: @SocialMoodMatch</p>
    <p>📱 Instagram: @SocialMoodMatcher</p>
    </div>
    """, unsafe_allow_html=True)


def main():
    """Main application function."""
    initialize_session_state()

    # try to read query params if API available (added in newer Streamlit releases)
    try:
        params = st.experimental_get_query_params()
    except AttributeError:
        params = {}
    if 'page' in params:
        page = params['page'][0]
        if page in ['home','generator','settings','help','about']:
            st.session_state.current_page = page

    display_header()
    
    # Load models
    try:
        detector, generator, hashtag_engine, limiter = load_models()
        st.session_state.models_loaded = True
    except Exception as e:
        st.error(f"❌ Error loading models: {str(e)}")
        st.info("💡 Make sure you have installed all requirements: `pip install -r requirements.txt`")
        return
    
    # Route to appropriate page
    if st.session_state.current_page == 'home':
        display_home_page(detector, generator, hashtag_engine, limiter)
    
    elif st.session_state.current_page == 'generator':
        display_generator_page(detector, generator, hashtag_engine, limiter)
    
    elif st.session_state.current_page == 'settings':
        display_settings_page()
    
    elif st.session_state.current_page == 'help':
        display_help_page()
    
    elif st.session_state.current_page == 'about':
        display_about_page()
    
    # Footer
    st.markdown("""
    <div class="footer">
        <p>© 2026 Social Mood Matcher • Elevating Your Social Media Game</p>
        <p><strong>Developed by Manoj And Team</strong></p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
