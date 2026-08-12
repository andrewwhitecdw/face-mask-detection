import os
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from data_utils.kaggle2kitti import kaggle2kitti


class TestKaggle2KittiInit(unittest.TestCase):
    def test_creates_directories_when_missing(self):
        with tempfile.TemporaryDirectory() as base:
            kaggle2kitti(
                images_dir=base,
                labels_dir=base,
                kitti_base_dir=os.path.join(base, 'kitti'),
                kitti_resize_dims=(960, 544),
                category_limit=[1, 1],
            )
            self.assertTrue(os.path.isdir(os.path.join(base, 'kitti', 'train', 'images')))
            self.assertTrue(os.path.isdir(os.path.join(base, 'kitti', 'train', 'labels')))

    def test_existing_directories_do_not_raise(self):
        with tempfile.TemporaryDirectory() as base:
            os.makedirs(os.path.join(base, 'kitti', 'train', 'images'))
            os.makedirs(os.path.join(base, 'kitti', 'train', 'labels'))
            kaggle2kitti(
                images_dir=base,
                labels_dir=base,
                kitti_base_dir=os.path.join(base, 'kitti'),
                kitti_resize_dims=(960, 544),
                category_limit=[1, 1],
            )

    def test_permission_error_propagates(self):
        with tempfile.TemporaryDirectory() as base:
            with patch('data_utils.kaggle2kitti.os.makedirs', side_effect=PermissionError):
                with self.assertRaises(PermissionError):
                    kaggle2kitti(
                        images_dir=base,
                        labels_dir=base,
                        kitti_base_dir=os.path.join(base, 'kitti'),
                        kitti_resize_dims=(960, 544),
                        category_limit=[1, 1],
                    )


if __name__ == '__main__':
    unittest.main()
