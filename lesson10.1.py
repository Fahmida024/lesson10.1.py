import cv2

capt=cv2.VideoCapture('bikevideo.mp4')
bikecas=cv2.CascadeClassifier('two_wheeler.xml')
while True:
    rat,frames=capt.read()
    grey=cv2.cvtColor(frames,cv2.COLOR_BGR2GRAY)
    bikes=bikecas.detectMultiScale(grey, 1.1, 1)
    for (x,y,w,h) in bikes:
        cv2.rectangle(frames, (x,y),(x+w, y+h), (255,0,255), 1,)
    cv2.imshow('bikes',frames)
    if cv2.waitKey(33)==27:
        break
cv2.destroyAllWindows()
    



