# Load SUMO native libraries before Torch to avoid Windows DLL order conflicts.
import world
import task
import trainer
import agent
import dataset
from common.registry import Registry
from common import interface
from common.utils import *
from utils.logger import *
import time
from datetime import datetime
import argparse


# parseargs
parser = argparse.ArgumentParser(description='Run Experiment')
parser.add_argument('--thread_num', type=int, default=4, help='number of threads')  # used in cityflow
parser.add_argument('--ngpu', type=str, default="-1", help='gpu to be used')  # choose gpu card
parser.add_argument('--prefix', type=str, default='test', help="the number of prefix in this running process")
parser.add_argument('--seed', type=int, default=None, help="seed for pytorch backend")
parser.add_argument('--debug', type=bool, default=True)
parser.add_argument('--interface', type=str, default="libsumo", choices=['libsumo','traci'], help="interface type") # libsumo(fast) or traci(slow)
parser.add_argument('--delay_type', type=str, default="apx", choices=['apx','real'], help="method of calculating delay") # apx(approximate) or real

parser.add_argument('-t', '--task', type=str, default="tsc", help="task type to run")
parser.add_argument('-a', '--agent', type=str, default="dqn", help="agent type of agents in RL environment")
parser.add_argument('-w', '--world', type=str, default="cityflow", choices=['cityflow','sumo'], help="simulator type")
parser.add_argument('-n', '--network', type=str, default="cityflow1x1", help="network name")
parser.add_argument('-d', '--dataset', type=str, default='onfly', help='type of dataset in training process')
parser.add_argument('--episodes', type=int, default=None, help='override training episode count')
parser.add_argument('--steps', type=int, default=None, help='override episode horizon')
parser.add_argument('--test-steps', type=int, default=None, help='override evaluation horizon')
parser.add_argument('--save-rate', type=int, default=None, help='override checkpoint interval')
parser.add_argument('--ippo-schedule', choices=['legacy', 'v2'], default='legacy',
                    help='v2: MacLight-derived validation/early-stop training cycle (ppo_pfrl only)')
parser.add_argument('--ippo-diagnostic', action='store_true',
                    help='no longer required (collision checking disabled 2026-11-25); kept for old commands')
parser.add_argument('--resume', action='store_true', help='v2: resume model_seed run from last.pt')
parser.add_argument('--train-demand-vph', nargs=2, type=int, default=None, metavar=('H', 'V'),
                    help='v2: training AND validation demand (veh/h per axis); default 2000 2000 (4000 total)')
parser.add_argument('--ippo-validation-interval', type=int, default=None,
                    help='v2 smoke tests only; the protocol value is 25')

args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.ngpu

logging_level = logging.INFO
if args.debug:
    logging_level = logging.DEBUG


class Runner:
    def __init__(self, pArgs):
        """
        instantiate runner object with processed config and register config into Registry class
        """
        self.config, self.duplicate_config = build_config(pArgs)
        for argument, section, key in (("episodes", "trainer", "episodes"),
                                       ("steps", "trainer", "steps"),
                                       ("test_steps", "trainer", "test_steps"),
                                       ("save_rate", "logger", "save_rate")):
            value = getattr(pArgs, argument, None)
            if value is not None:
                self.config[section][key] = value
        if pArgs.ippo_schedule == 'v2':
            if pArgs.agent != 'ppo_pfrl':
                raise ValueError('--ippo-schedule v2 supports only -a ppo_pfrl')
            self.config['model']['rollout_per_episode'] = True
            self.config['model']['test_model'] = False  # frozen tests use the evaluation protocol
            self.config['trainer']['ippo_schedule'] = {
                'diagnostic': pArgs.ippo_diagnostic, 'resume': pArgs.resume,
                'max_episodes': pArgs.episodes,  # None -> 1000; 200 for the pilot
                'validation_interval': pArgs.ippo_validation_interval,
                'train_demand_vph': pArgs.train_demand_vph}
        self.config_registry()

    def config_registry(self):
        """
        Register config into Registry class
        """

        interface.Command_Setting_Interface(self.config)
        interface.Logger_param_Interface(self.config)  # register logger path
        interface.World_param_Interface(self.config)
        world_settings = Registry.mapping['world_mapping']['setting'].param
        if world_settings.get('action_mode') == 'green_split_2phase':
            from world.green_split import GreenSplitExecutor
            green, clearance, physical = (world_settings['effective_green_cycle_s'],
                                          world_settings['clearance_per_transition_s'],
                                          world_settings['physical_cycle_s'])
            # The executor takes its cycle from the cfg; the settings must be self-consistent
            # and the green cycle a multiple of the 11-action grid (tenths of the cycle).
            if green % 10 or physical != green + 2 * clearance:
                raise ValueError('green_split_2phase cycle settings are inconsistent: '
                                 f'green={green}, clearance={clearance}, physical={physical}')
            self.config['trainer']['action_interval'] = world_settings['physical_cycle_s']
        if self.config['model'].get('graphic', False):
            param = Registry.mapping['world_mapping']['setting'].param
            if self.config['command']['world'] in ['cityflow', 'sumo']:
                roadnet_path = param['dir'] + param['roadnetFile']
            else:
                roadnet_path = param['road_file_addr']
            interface.Graph_World_Interface(roadnet_path)  # register graphic parameters in Registry class
        interface.Logger_path_Interface(self.config)
        # make output dir if not exist
        if not os.path.exists(Registry.mapping['logger_mapping']['path'].path):
            os.makedirs(Registry.mapping['logger_mapping']['path'].path)        
        interface.Trainer_param_Interface(self.config)
        interface.ModelAgent_param_Interface(self.config)

    def run(self):
        logger = setup_logging(logging_level)
        self.trainer = Registry.mapping['trainer_mapping']\
            [Registry.mapping['command_mapping']['setting'].param['task']](logger)
        self.task = Registry.mapping['task_mapping']\
            [Registry.mapping['command_mapping']['setting'].param['task']](self.trainer)
        start_time = time.time()
        self.task.run()
        logger.info(f"Total time taken: {time.time() - start_time}")


if __name__ == '__main__':
    test = Runner(args)
    test.run()

