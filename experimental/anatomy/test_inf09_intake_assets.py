import gzip
import tempfile
import unittest
import zipfile
from pathlib import Path
import numpy as np
import nibabel as nib
from imaging_intake import identify, normalize, extract_archive
from computational_assets import Registry

SID="12345678-1234-4234-8234-123456789abc"

class IntakeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
    def test_compressed_volume(self):
        p=self.root/"scan.nii.gz"
        im=nib.Nifti1Image(np.full((4,5,6),-700,dtype=np.int16),np.diag([1,1,2,1]))
        im.header.set_xyzt_units("mm")
        im.set_sform(im.affine,code=1)
        nib.save(im,str(p))
        self.assertEqual(identify(p),"gzip_nifti_candidate")
        r=normalize(p,self.root/"output",SID,modality="CT",quantity="HU")
        self.assertEqual(r["normalized"]["shape"],[4,5,6])
        self.assertEqual(r["normalized"]["spacing_mm"],[1,1,2])
        self.assertEqual(r["normalized"]["intensity_range"],[-700,-700])
        self.assertFalse(r["deidentification_certified"])
        q=r["normalized"]["quality"]
        self.assertEqual(q["source_sha256"],r["normalized"]["sha256"])
        self.assertEqual(q["voxel_count"],120)
        self.assertEqual(q["technical_status"],"PASS_WITH_REVIEW_FLAGS")
        self.assertEqual(q["constant_slices"],6)
        self.assertEqual(q["identical_adjacent_slice_pairs"],5)
        self.assertFalse(q["clinical_navigation_allowed"])
    def test_classic_dicom_directory_and_zip(self):
        from pydicom.dataset import FileDataset, FileMetaDataset
        from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
        source=self.root/"series";source.mkdir()
        study,series,frame=(generate_uid() for _ in range(3))
        for k in (2,0,1):
            meta=FileMetaDataset()
            meta.MediaStorageSOPClassUID=CTImageStorage
            meta.MediaStorageSOPInstanceUID=generate_uid()
            meta.TransferSyntaxUID=ExplicitVRLittleEndian
            ds=FileDataset(str(source/f"slice-{k}.dcm"),{},file_meta=meta,preamble=bytes(128))
            ds.SOPClassUID=CTImageStorage;ds.SOPInstanceUID=meta.MediaStorageSOPInstanceUID
            ds.StudyInstanceUID=study;ds.SeriesInstanceUID=series;ds.FrameOfReferenceUID=frame
            ds.Modality="CT";ds.Rows=4;ds.Columns=5
            ds.ImageOrientationPatient=[1,0,0,0,1,0];ds.ImagePositionPatient=[0,0,2*k]
            ds.PixelSpacing=[0.8,0.5];ds.RescaleType="HU";ds.RescaleSlope=1;ds.RescaleIntercept=-1024
            ds.SamplesPerPixel=1;ds.PhotometricInterpretation="MONOCHROME2"
            ds.BitsAllocated=16;ds.BitsStored=16;ds.HighBit=15;ds.PixelRepresentation=0
            ds.PixelData=(np.arange(20,dtype="<u2")+100*k).tobytes()
            ds.save_as(str(source/f"slice-{k}.dcm"),enforce_file_format=True)
        archive=self.root/"series.zip"
        with zipfile.ZipFile(archive,"w") as z:
            for p in source.iterdir():z.write(p,p.name)
        for name,path in (("directory",source),("zip",archive)):
            report=normalize(path,self.root/name,SID,modality="CT")
            q=report["normalized"]["quality"]
            self.assertEqual(q["quantity_evidence"],"DICOM_linear_rescale")
            self.assertEqual(q["shape"],[5,4,3])
            self.assertEqual(q["voxel_count"],60)
            self.assertEqual(q["intensity_range"],[-1024,-805])
            np.testing.assert_allclose(q["spacing_mm"],[.5,.8,2],rtol=1e-6)
            self.assertFalse(q["deidentification_certified"])
    def test_archive_traversal(self):
        p=self.root/"bad.zip"
        with zipfile.ZipFile(p,"w") as z: z.writestr("../escape.dcm",b"test")
        with self.assertRaises(ValueError): extract_archive(p,self.root/"stage")
        self.assertFalse((self.root/"escape.dcm").exists())
    def test_non_ct_blocked(self):
        p=self.root/"a.nrrd";p.write_bytes(b"NRRD0005")
        self.assertEqual(identify(p),"nrrd_not_supported")
        with self.assertRaises(ValueError): normalize(p,self.root/"output",SID,modality="MR")

class AssetTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.reg=Registry(self.root,SID)
        for f in ("source.nii","filtered.nii","mask.nii"): (self.root/f).write_bytes(f.encode())
    def add(self,path,kind,parents=()):
        return self.reg.add(path,kind,quantity="test",units="1",frame_id="RAS-test",parents=parents,operation="fixture",version="1")
    def test_lineage(self):
        a=self.add("source.nii","source_volume")
        b=self.add("filtered.nii","processed_volume",[a])
        c=self.add("mask.nii","label_mask",[b])
        self.assertEqual(self.reg.descendants(a),[b,c])
        self.assertEqual(self.reg.descendants(b),[c])
        self.assertEqual(len(self.reg.export()["assets"]),3)
    def test_modified_bytes(self):
        self.add("source.nii","source_volume")
        (self.root/"source.nii").write_bytes(b"changed")
        with self.assertRaises(ValueError): self.reg.verify()
    def test_missing_parent(self):
        with self.assertRaises(ValueError): self.add("mask.nii","label_mask",["unknown"])
    def test_traversal(self):
        with self.assertRaises(ValueError): self.add("../source.nii","source_volume")
