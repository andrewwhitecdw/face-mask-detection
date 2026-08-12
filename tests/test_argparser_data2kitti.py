import sys
import unittest
from unittest.mock import patch

from data_utils.argparser_data2kitti import argparser_data2kitti


class TestArgparserData2Kitti(unittest.TestCase):
    def _parse(self, argv):
        parser = argparser_data2kitti()
        with patch.object(sys, 'argv', argv):
            return parser.make_args()

    def test_requires_one_mode(self):
        with self.assertRaises(SystemExit):
            self._parse(['data2kitti.py', '--kitti-base-path', '/tmp/kitti'])

    def test_accepts_train(self):
        args = self._parse(['data2kitti.py', '--train', '--kitti-base-path', '/tmp/kitti'])
        self.assertTrue(args.train)
        self.assertFalse(args.val)
        self.assertFalse(args.check_labels)

    def test_accepts_val(self):
        args = self._parse(['data2kitti.py', '--val', '--kitti-base-path', '/tmp/kitti'])
        self.assertTrue(args.val)

    def test_accepts_check_labels(self):
        args = self._parse(['data2kitti.py', '--check_labels', '--kitti-base-path', '/tmp/kitti'])
        self.assertTrue(args.check_labels)

