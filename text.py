from pypdf import PdfReader
from PIL import Image
reader = PdfReader("samplefolder/sample-1.pdf")
print(len(reader.pages))

for page in reader.pages:
    text = page.extract_text()
    print(text)
