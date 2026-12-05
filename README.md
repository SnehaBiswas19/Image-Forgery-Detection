# Image Forgery Detection System

## Run kaise karein (Python 3.9+)
    pip install -r requirements.txt
    python app.py
Browser me kholein: http://127.0.0.1:5050

Demo: "Forged sample" dabayein, phir "Detect Forgery".

## Files
| File | Kaam |
|---|---|
| app.py | Flask web server |
| forensics.py | Chaaron analysis methods |
| templates/index.html | User interface |
| samples/ | Demo images (scikit-image ki CC0 coffee photo; forged copy me ek hissa copy-paste hai) |
| test_project.py | Basic tests |

## Methods (viva ke liye)
1. **Copy-move (SIFT + RANSAC):** SIFT image ke distinctive points nikalta hai. Same image me door-door ke milte-julte points match hote hain. RANSAC galat matches hata kar wahi rakhta hai jo ek hi shift/rotation/scale follow karte hain. 10 ya zyada ho to flag.
2. **ELA:** Image ko JPEG quality 90 par dobara save karke difference dekhte hain. Alag compression history wala hissa alag chamak sakta hai.
3. **Noise map:** Median filter se noise alag karte hain. Doosri image se jode gaye hisse ka noise alag ho sakta hai.
4. **Metadata:** EXIF ke Software tag me editor ka naam check karte hain.

## Evidence score
`score = 100 * matches / (matches + 10)`. Matches 0 to score 0, 10 matches to 50. Ye heuristic hai, probability ya accuracy nahi. Sirf copy-move par based hai.

## Original se comparison
Original photo bhi dene par `compare.py` dono ko same size par lata hai (zarurat ho to SIFT + homography se align), difference nikalta hai aur badle hue hisson par red box banata hai. Ye blind detection nahi hai: original photo zaroori hai. Color filter ya brightness change bhi "Modified" dikhega.

## Limitations (ye sach me batayein)
- Automatic verdict sirf copy-move aur metadata par based hai. ELA aur noise map sirf visual clues hain.
- Repeating patterns (tiles, windows) par false positive aa sakta hai.
- Smooth area ki copy miss ho sakti hai.
- Splicing aur AI-generated/deepfake images automatically detect nahi hoti.
- Demo forgery khud banayi gayi hai, ye accuracy ka proof nahi hai.

## Sawal jo pooche ja sakte hain
- **SIFT kyun?** Rotation aur scale badalne par bhi features match ho jate hain.
- **RANSAC kyun?** Random galat matches (outliers) hatane ke liye.
- **Isme deep learning hai?** Nahi, ye version classical computer vision hai. EfficientNet-B0 deepfake model agla module ho sakta hai.
- **Future work:** CNN model jodna, CASIA dataset par accuracy measure karna.
