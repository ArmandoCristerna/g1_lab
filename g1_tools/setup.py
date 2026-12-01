from setuptools import find_packages, setup

package_name = 'g1_tools'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/g1.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='armando',
    maintainer_email='009171169@coyote.csusb.edu',
    description='TODO: Package description',
    license='BSD-3-Clause',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'arm_monitor = g1_tools.arm_monitor:main',
            'foot_finder = g1_tools.foot_finder:main',
        ],
    },
)
