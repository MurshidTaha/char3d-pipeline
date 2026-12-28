import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from fastapi.testclient import TestClient
from backend import main, worker

class UploadTests(unittest.TestCase):
    def test_image_only_safe_names_and_job_submission(self):
        buffer=io.BytesIO()
        Image.new("RGB",(24,24),"blue").save(buffer,"PNG")
        fields={"character_name":"Test Character","character_description":"Fixture","organism_type":"human","style_mode":"stylized"}
        with tempfile.TemporaryDirectory() as folder, patch.object(main,"UPLOADS_DIR",Path(folder)), patch.object(worker,"enqueue_job") as enqueue:
            client=TestClient(main.app)
            result=client.post("/jobs",data=fields,files={"reference_image":("../../unsafe.png",buffer.getvalue(),"image/png")})
            self.assertEqual(result.status_code,200)
            job=enqueue.call_args.args[0]
            self.assertEqual(Path(job.reference_image_path).parent,Path(folder))
            self.assertEqual(Path(job.reference_image_path).suffix,".png")
            bad=client.post("/jobs",data=dict(fields,character_name="../escape"),files={"reference_image":("image.png",buffer.getvalue(),"image/png")})
            self.assertEqual(bad.status_code,422)
            invalid=client.post("/jobs",data=fields,files={"reference_image":("image.png",b"invalid","image/png")})
            self.assertEqual(invalid.status_code,422)
            self.assertEqual(enqueue.call_count,1)
if __name__=="__main__":unittest.main()
