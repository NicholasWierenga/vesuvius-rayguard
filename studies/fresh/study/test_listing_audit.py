"""No network or study inputs required. Run beside listing_audit.py."""
import unittest
from listing_audit import _check_xml, _request_path


PREFIX='demo/volumes/0/17/9/'
PRESENT=PREFIX+'3'
ABSENT=PREFIX+'4'
GOOD=f"""<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
<Name>vesuvius-challenge-open-data</Name><Prefix>{PREFIX}</Prefix>
<Delimiter>/</Delimiter><KeyCount>1</KeyCount><IsTruncated>false</IsTruncated>
<Contents><Key>{PRESENT}</Key><Size>2097152</Size></Contents></ListBucketResult>"""


def check(xml):
    return _check_xml(xml.encode(),PREFIX,{ABSENT},{PRESENT})


class TestListingAudit(unittest.TestCase):
    def test_accept_complete(self):
        self.assertEqual(check(GOOD),1)

    def test_bad_identity_or_contents(self):
        for original, changed in [
                ('vesuvius-challenge-open-data','other-bucket'),
                ('<Prefix>'+PREFIX,'<Prefix>different/'),
                ('<Delimiter>/','<Delimiter>.'),
                ('<KeyCount>1','<KeyCount>2'),
                ('false','true'),
                (PRESENT,ABSENT),
                (PRESENT,PREFIX+'8'),
                (PRESENT,'unrelated/3'),
                ('2097152','1'),
                ('<Contents>','<NextContinuationToken>k</NextContinuationToken><Contents>')]:
            with self.subTest(changed=changed):
                with self.assertRaises(ValueError):
                    check(GOOD.replace(original,changed))

    def test_duplicate(self):
        dup=GOOD[GOOD.index('<Contents>'):GOOD.index('</ListBucketResult>')]
        repeated=GOOD.replace('<Contents>',dup+'<Contents>').replace('<KeyCount>1','<KeyCount>2')
        with self.assertRaises(ValueError):
            check(repeated)

    def test_request_identity(self):
        rel=_request_path(PREFIX)
        self.assertTrue(rel.startswith('metadata/') and rel.endswith('.xml'))
        self.assertNotEqual(rel,_request_path(PREFIX+'1/'))


if __name__=='__main__':
    unittest.main()
