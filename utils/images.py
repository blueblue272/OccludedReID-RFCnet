import glob
import os.path as osp
import re


class Market1501(object):
    """
    Market1501

    Reference:
    Zheng et al. Scalable Person Re-identification: A Benchmark. ICCV 2015.

    URL: http://www.liangzheng.org/Project/project_reid.html
    
    Dataset statistics:
    # identities: 1501 (+1 for background)
    # images: 12936 (train) + 3368 (query) + 15913 (gallery)
    """
    dataset_dir = 'Market'

    def __init__(self, root='data', **kwargs):
        if osp.isdir(osp.join(root, 'bounding_box_train')):
            self.dataset_dir = root
        else:
            self.dataset_dir = osp.join(root, self.dataset_dir)
        self.train_dir = osp.join(self.dataset_dir, 'bounding_box_train')
        self.query_dir = osp.join(self.dataset_dir, 'query')
        self.gallery_dir = osp.join(self.dataset_dir, 'bounding_box_test')

        self._check_before_run()

        train, num_train_pids, num_train_imgs = self._process_dir(self.train_dir, relabel=True)
        query, num_query_pids, num_query_imgs = self._process_dir(self.query_dir, relabel=False)
        gallery, num_gallery_pids, num_gallery_imgs = self._process_dir(self.gallery_dir, relabel=False)
        num_total_pids = num_train_pids + num_query_pids
        num_total_imgs = num_train_imgs + num_query_imgs + num_gallery_imgs

        print("=> Market1501 loaded")
        print("Dataset statistics:")
        print("  ------------------------------")
        print("  subset   | # ids | # images")
        print("  ------------------------------")
        print("  train    | {:5d} | {:8d}".format(num_train_pids, num_train_imgs))
        print("  query    | {:5d} | {:8d}".format(num_query_pids, num_query_imgs))
        print("  gallery  | {:5d} | {:8d}".format(num_gallery_pids, num_gallery_imgs))
        print("  ------------------------------")
        print("  total    | {:5d} | {:8d}".format(num_total_pids, num_total_imgs))
        print("  ------------------------------")

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids = num_train_pids
        self.num_query_pids = num_query_pids
        self.num_gallery_pids = num_gallery_pids

    def _check_before_run(self):
        """Check if all files are available before going deeper"""
        if not osp.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        if not osp.exists(self.train_dir):
            raise RuntimeError("'{}' is not available".format(self.train_dir))
        if not osp.exists(self.query_dir):
            raise RuntimeError("'{}' is not available".format(self.query_dir))
        if not osp.exists(self.gallery_dir):
            raise RuntimeError("'{}' is not available".format(self.gallery_dir))

    def _process_dir(self, dir_path, relabel=False, label_start=0):
        img_paths = sorted(glob.glob(osp.join(dir_path, '*.jpg')))
        pattern = re.compile(r'([-\d]+)_c(\d)')

        pid_container = set()
        for img_path in img_paths:
            pid, _ = map(int, pattern.search(img_path).groups())
            if pid == -1: continue  # junk images are just ignored
            pid_container.add(pid)
        pid2label = {pid:label for label, pid in enumerate(pid_container)}

        dataset = []
        for img_path in img_paths:
            pid, camid = map(int, pattern.search(img_path).groups())
            if pid == -1: continue  # junk images are just ignored
            if label_start == 0:
                assert 0 <= pid <= 1501  # pid == 0 means background
            assert 1 <= camid <= 6
            camid -= 1 # index starts from 0
            if relabel: pid = pid2label[pid] + label_start
            dataset.append((img_path, pid, camid))

        num_pids = len(pid_container)
        num_imgs = len(dataset)
        return dataset, num_pids, num_imgs


class MSMT17(object):
    """
    MSMT17

    Reference:
    Wei et al. Person Transfer GAN to Bridge Domain Gap for Person Re-Identification. CVPR 2018.

    URL: http://www.pkuvmc.com/publications/msmt17.html
    
    Dataset statistics:
    # identities: 4101
    # images: 32621 (train) + 11659 (query) + 82161 (gallery)
    # cameras: 15
    """
    dataset_dir = 'MSMT17_V1'

    def __init__(self, root='data', **kwargs):
        flat_splits = ('bounding_box_train', 'query', 'bounding_box_test')
        if osp.isdir(osp.join(root, flat_splits[0])):
            self.dataset_dir = root
            train, query, gallery = [
                self._read_flat_split(osp.join(root, split)) for split in flat_splits
            ]
        else:
            self.dataset_dir = root if osp.isfile(osp.join(root, 'list_train.txt')) else osp.join(root, self.dataset_dir)
            train, query, gallery = [
                self._read_manifest(osp.join(self.dataset_dir, directory),
                                    osp.join(self.dataset_dir, f'list_{split}.txt'))
                for directory, split in (('train', 'train'), ('test', 'query'), ('test', 'gallery'))
            ]

        train_ids = sorted({pid for _, pid, _ in train})
        train_labels = {pid: label for label, pid in enumerate(train_ids)}
        train = [(path, train_labels[pid], camera) for path, pid, camera in train]
        num_train_pids = len(train_ids)
        num_query_pids = len({pid for _, pid, _ in query})
        num_gallery_pids = len({pid for _, pid, _ in gallery})
        num_train_imgs, num_query_imgs, num_gallery_imgs = map(len, (train, query, gallery))

        num_total_pids = num_train_pids + num_query_pids
        num_total_imgs = num_train_imgs + num_query_imgs + num_gallery_imgs

        print("=> MSMT17 loaded")
        print("Dataset statistics:")
        print("  ------------------------------")
        print("  subset   | # ids | # images")
        print("  ------------------------------")
        print("  train    | {:5d} | {:8d}".format(num_train_pids, num_train_imgs))
        print("  query    | {:5d} | {:8d}".format(num_query_pids, num_query_imgs))
        print("  gallery  | {:5d} | {:8d}".format(num_gallery_pids, num_gallery_imgs))
        print("  ------------------------------")
        print("  total    | {:5d} | {:8d}".format(num_total_pids, num_total_imgs))
        print("  ------------------------------")

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids = num_train_pids
        self.num_query_pids = num_query_pids
        self.num_gallery_pids = num_gallery_pids

    @staticmethod
    def _read_flat_split(directory):
        samples = []
        for path in sorted(glob.glob(osp.join(directory, '*.jpg'))):
            match = re.fullmatch(r'(\d+)_c(\d+)_\d+\.jpg', osp.basename(path))
            if match is None:
                raise ValueError(f'Invalid MSMT17 filename: {path}')
            pid, camera = map(int, match.groups())
            if not 1 <= camera <= 15:
                raise ValueError(f'Invalid MSMT17 camera: {path}')
            samples.append((path, pid, camera))
        if not samples:
            raise ValueError(f'No MSMT17 images found in {directory}')
        return samples

    @staticmethod
    def _read_manifest(directory, manifest):
        if not osp.isdir(directory):
            raise FileNotFoundError(directory)
        samples = []
        with open(manifest, encoding='utf-8') as stream:
            for line in stream:
                if not line.strip():
                    continue
                relative_path, pid = line.split()
                camera = int(osp.basename(relative_path).split('_')[2])
                if not 1 <= camera <= 15:
                    raise ValueError(f'Invalid MSMT17 camera: {relative_path}')
                samples.append((osp.join(directory, relative_path), int(pid), camera))
        if not samples:
            raise ValueError(f'Empty MSMT17 split: {manifest}')
        return samples
