                                                                                     
import sys
from experiments import main
if __name__=='__main__':
 if '--profile' not in sys.argv:sys.argv.extend(['--profile','confirm'])
 main()
