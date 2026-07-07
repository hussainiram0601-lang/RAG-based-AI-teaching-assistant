import os
import subprocess
files = os.listdir("videos")
for file in files:
    tutorial_name = file.split(" [")[0].split(" #")[1]
    file_name = file.split(" | ")[0]
    print(tutorial_name , file_name)
    subprocess.run(["ffmpeg","-i",f"videos/{file}",f"audios/{tutorial_name}_{file_name}.mp3"])