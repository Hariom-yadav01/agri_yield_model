import os
import sys
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException

URL = os.environ["APP_URL"]
BTN = "//button[contains(., 'get this app back up')]"

opts = Options()
for a in ("--headless=new", "--no-sandbox", "--disable-dev-shm-usage"):
    opts.add_argument(a)
driver = webdriver.Chrome(options=opts)

try:
    driver.get(URL)
    try:
        btn = WebDriverWait(driver, 20).until(EC.element_to_be_clickable((By.XPATH, BTN)))
        btn.click()
        print("Wake button clicked")
        WebDriverWait(driver, 90).until(EC.invisibility_of_element_located((By.XPATH, BTN)))
        print("App is waking up")
    except TimeoutException:
        print("No wake button found; app already awake")
except Exception as e:
    print(f"Error: {e}")
    sys.exit(1)
finally:
    driver.quit()
